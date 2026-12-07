#include "rknpu_api.h"

#include <npu_hw.h>
#include <npu_matmul.h>
#include <npu_requant.h>
#include <rocket_matmul.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdlib>

extern "C" {
rocket_i8_ctx * rocket_i8_ctx_create_decode(int threads) __attribute__((weak));
rocket_i8_ctx * rocket_i8_ctx_create_prefill(int threads, int rows) __attribute__((weak));
rocket_i4_ctx * rocket_i4_ctx_create_decode(void) __attribute__((weak));
rocket_stream * rocket_stream_create_npu(int threads) __attribute__((weak));
rocket_weights * rocket_stream_pack_weights(rocket_stream *, int, int, int, const _Float16 *, size_t *) __attribute__((weak));
void rocket_stream_free_weights(rocket_stream *, rocket_weights *) __attribute__((weak));
int rocket_matmul_fp16_stream_prepacked(rocket_stream *, int, int, int, const _Float16 *, _Float16 *, rocket_weights *) __attribute__((weak));
}

static bool matmul_layout_supported(const rknpu_matmul_operand & operand, bool allow_rows, size_t min_stride, uint32_t max_atoms) {
    if (operand.layout == RKNPU_LAYOUT_CUBE) return operand.row_stride_bytes == 0;
    return allow_rows && operand.layout == RKNPU_LAYOUT_ROW_MAJOR &&
            operand.row_stride_bytes >= min_stride && operand.row_stride_bytes % 16 == 0 &&
            operand.row_stride_bytes / 16 <= max_atoms;
}

static bool matmul_type_supported(const rknpu_matmul_program & program) {
    const auto type = program.input.type;
    const auto output = program.output.type;
    if (type != program.weights.type || program.weights.layout != RKNPU_LAYOUT_PACKED_WEIGHTS ||
            program.weights.row_stride_bytes) return false;
    switch (type) {
        case RKNPU_TYPE_I8:  return output == RKNPU_TYPE_I32 || output == RKNPU_TYPE_I8;
        case RKNPU_TYPE_I16: return output == RKNPU_TYPE_I32;
        case RKNPU_TYPE_F16: return output == RKNPU_TYPE_F16 || output == RKNPU_TYPE_F32;
        default: return false;
    }
}

static int encode_matmul_requant(const rknpu_matmul_program & program, uint64_t * words, uint32_t & count) {
    if (program.k % 32 || program.n % 32 || program.m > 1022 || program.accumulate || program.ew_mul ||
            program.output_offset) return -ENOTSUP;
    const auto & requant = program.requant;
    const auto * bias = requant.bias.buffer;
    const size_t offset = requant.bias.offset_bytes;
    const size_t bytes = program.n * sizeof(int32_t);
    if (!bias || !bias->handle || offset > bias->size || bytes > bias->size - offset ||
            bias->dma_address > UINT32_MAX || offset > UINT32_MAX - bias->dma_address ||
            !std::isnormal(requant.scale) || requant.scale <= 0) return -EINVAL;
    const uint64_t bias_iova = bias->dma_address + offset;
    if (bias_iova % 16 || bytes - 1 > UINT32_MAX - bias_iova ||
            ((program.input.iova | program.weights.iova | program.output.iova) & 15)) return -EINVAL;
    unsigned multiplier, shift;
    npu_out_cvt_pair(requant.scale, &multiplier, &shift);
    if (!shift || shift > 63) return -EINVAL;

    // A 1x1 convolution shares the INT8 matmul weight layout and provides hardware requantization.
    conv_params_t native{};
    native.ih = native.oh = program.m;
    native.ic = program.k;
    native.oc = program.n;
    native.iw = native.ow = native.kh = native.kw = 1;
    native.stride_x = native.stride_y = native.dil_x = native.dil_y = 1;
    native.input_iova = program.input.iova;
    native.weights_iova = program.weights.iova;
    native.output_iova = program.output.iova;
    native.bias_iova = bias_iova;
    native.int8_out = 1;
    native.in_scale = requant.scale;
    native.w_scale = native.out_scale = 1.0f;
    native.input_zero_point = native.weight_zero_point = 128;
    native.output_zero_point = int(requant.zero_point) + 128;
    native.tasks = words;
    const int status = gen_conv2d_int8(&native);
    count = native.task_count;
    return status;
}

int rknpu_encode_matmul(rknpu_matmul_program * program) {
    if (!program) return -EINVAL;
    auto & commands = program->commands;
    commands.word_count = 0;
    if (!commands.data || !program->m || !program->k || !program->n ||
            program->m > UINT16_MAX || program->k > UINT16_MAX || program->n > UINT16_MAX ||
            program->input.iova > UINT32_MAX || program->weights.iova > UINT32_MAX ||
            program->output.iova > UINT32_MAX || program->add_iova > UINT32_MAX) return -EINVAL;

    const auto type = program->input.type;
    const auto out_type = program->output.type;
    if (!matmul_type_supported(*program)) return -ENOTSUP;

    const bool fp16 = type == RKNPU_TYPE_F16;
    if (!matmul_layout_supported(program->input, fp16, program->k * 2, 0x0fffffff) ||
            !matmul_layout_supported(program->output, fp16, program->n * (out_type == RKNPU_TYPE_F32 ? 4 : 2), 0x2000) ||
            (program->output_offset && type != RKNPU_TYPE_I8) ||
            (type == RKNPU_TYPE_I8 && program->ew_mul) ||
            (type == RKNPU_TYPE_I16 && (program->accumulate || program->ew_mul))) return -ENOTSUP;

    // The vendor encoder's RK3588 command fits 256 words and takes no capacity argument.
    uint64_t words[RKNPU_F16_MATMUL_SLOT_WORDS];
    gemm_params_t native{};
    native.m = program->m;
    native.k = program->k;
    native.n = program->n;
    native.input_iova = program->input.iova;
    native.weights_iova = program->weights.iova;
    native.output_iova = program->output.iova;
    native.tasks = words;
    native.fp16_out = out_type == RKNPU_TYPE_F16;
    native.accumulate = program->accumulate;
    native.ew_mul = program->ew_mul;
    native.add_iova = program->add_iova;
    native.a_row_atoms = program->input.row_stride_bytes / 16;
    native.c_row_atoms = program->output.row_stride_bytes / 16;
    const auto encode = type == RKNPU_TYPE_I8 ? gen_gemm_int8 : type == RKNPU_TYPE_I16 ? gen_gemm_int16 : gen_gemm_fp16;
    const int status = out_type == RKNPU_TYPE_I8 ? encode_matmul_requant(*program, words, native.task_count) : encode(&native);
    if (status) return status;
    if (!native.task_count || native.task_count > sizeof(words) / sizeof(words[0])) return -EIO;
    if (native.task_count > commands.capacity_words) return -ENOSPC;

    // Vendor diagnostics can override the write precision even when encoding succeeds.
    constexpr uint64_t register_mask = REGCMD(0xffff, 0xffff, 0);
    constexpr uint64_t format_register = REGCMD(TARGET_DPU, 0x4010, 0);
    const auto * end = words + native.task_count;
    const auto * format = std::find_if(static_cast<const uint64_t *>(words), end, [](uint64_t word) {
        return (word & register_mask) == format_register;
    });
    const unsigned expected = out_type == RKNPU_TYPE_I8 ? PREC_INT8 : out_type == RKNPU_TYPE_I32 ? PREC_INT32 :
            out_type == RKNPU_TYPE_F16 ? PREC_FP16 : PREC_FP32;
    constexpr unsigned out_precision_shift = 16 + 29;
    if (format == end || ((*format >> out_precision_shift) & 7) != expected) return -ENOTSUP;
    if (program->output_offset) {
        constexpr uint64_t out_cvt_offset = REGCMD(TARGET_DPU, 0x4080, 0);
        auto * end = words + native.task_count;
        auto * reg = std::find(words, end, out_cvt_offset);
        if (reg == end) return -EINVAL;
        *reg = REGCMD(TARGET_DPU, 0x4080, uint32_t(program->output_offset));
    }
    std::copy_n(words, native.task_count, commands.data);
    commands.word_count = native.task_count;
    return 0;
}

void rknpu_quantize_scale(float scale, unsigned * multiplier, unsigned * shift) {
    npu_out_cvt_pair(scale, multiplier, shift);
}

int rknpu_weight_offset_i8(int width, int column, int channel) {
    return gemm_weight_index_int8(width, column, channel);
}

int rknpu_weight_offset_i16(int width, int column, int channel) {
    return gemm_weight_index_int16(width, column, channel);
}

int rknpu_weight_offset_f16(int width, int column, int channel) {
    return gemm_weight_index_fp16(width, column, channel);
}

int rknpu_plan_matmul(const rknpu_matmul_program * program, rknpu_matmul_tile * tile) {
    if (!program || !tile) return -EINVAL;
    *tile = {};
    if (!program->m || !program->k || !program->n ||
            program->m > INT_MAX || program->k > INT_MAX || program->n > INT_MAX) return -EINVAL;
    if (!matmul_type_supported(*program)) return -ENOTSUP;

    const auto type = program->input.type;
    const auto output = program->output.type;
    const bool fp16 = type == RKNPU_TYPE_F16;
    const size_t input_size = type == RKNPU_TYPE_I8 ? 1 : 2;
    const size_t output_size = output == RKNPU_TYPE_I8 ? 1 : output == RKNPU_TYPE_F16 ? 2 : 4;
    if (program->k > UINT32_MAX / input_size || program->n > UINT32_MAX / output_size ||
            !matmul_layout_supported(program->input, fp16, program->k * input_size, 0x0fffffff) ||
            !matmul_layout_supported(program->output, fp16, program->n * output_size, 0x2000)) return -ENOTSUP;

    const auto plan = type == RKNPU_TYPE_I8 ? rocket_matmul_plan_int8 :
            type == RKNPU_TYPE_I16 ? rocket_matmul_plan_int16 : rocket_matmul_plan;
    rknpu_matmul_tile result{};
    const int count = plan(fp16 && program->m == 1 ? 4 : program->m, program->k, program->n, &result.m, &result.k, &result.n);
    if (count < 0) return count;
    if (output == RKNPU_TYPE_I8 && (uint32_t(result.k) < program->k || result.m > 1022)) return -ENOTSUP;

    result.input_channel_block = 16 / input_size;
    result.weight_column_block = type == RKNPU_TYPE_I8 ? 32 : 16;
    result.weight_channel_block = 32;
    result.output_channel_block = 16 / output_size;
    const auto round_up = [](size_t value, size_t block) { return (value + block - 1) / block * block; };
    const size_t rows = round_up(result.m, 4);
    const size_t k = round_up(result.k, result.weight_channel_block);
    const size_t weight_columns = round_up(result.n, result.weight_column_block);
    const size_t output_columns = round_up(result.n, 16);
    result.input_bytes = program->input.row_stride_bytes ? (result.m - 1) * size_t(program->input.row_stride_bytes) +
            result.k * input_size : rows * k * input_size;
    result.weights_bytes = k * weight_columns * input_size;
    result.output_bytes = program->output.row_stride_bytes ? (result.m - 1) * size_t(program->output.row_stride_bytes) +
            result.n * output_size : rows * output_columns * output_size;
    if (output == RKNPU_TYPE_I8) result.bias_bytes = result.n * sizeof(int32_t);
    *tile = result;
    return count;
}

int rknpu_matmul_i8(int fd, int m, int k, int n, const int8_t * input, const int8_t * weights, int32_t * output) {
    return rocket_matmul_int8(fd, m, k, n, input, weights, output);
}

bool rknpu_i8_decode_supported(void) {
    return rocket_i8_ctx_create_decode != nullptr;
}

rknpu_i8_ctx * rknpu_i8_ctx_create_decode(int threads) {
    auto * ctx = rocket_i8_ctx_create_decode ? rocket_i8_ctx_create_decode(threads) : rocket_i8_ctx_create(threads);
    return reinterpret_cast<rknpu_i8_ctx *>(ctx);
}

rknpu_i8_ctx * rknpu_i8_ctx_create_prefill(int threads, int rows) {
    auto * ctx = rocket_i8_ctx_create_prefill ? rocket_i8_ctx_create_prefill(threads, rows) : rocket_i8_ctx_create(threads);
    return reinterpret_cast<rknpu_i8_ctx *>(ctx);
}

void rknpu_i8_ctx_free(rknpu_i8_ctx * ctx) {
    rocket_i8_ctx_free(reinterpret_cast<rocket_i8_ctx *>(ctx));
}

rknpu_i8_weights * rknpu_i8_weights_pack(rknpu_i8_ctx * ctx, int m, int k, int n, const int8_t * weights) {
    return reinterpret_cast<rknpu_i8_weights *>(rocket_i8_weights_pack(reinterpret_cast<rocket_i8_ctx *>(ctx), m, k, n, weights));
}

rknpu_i8_weights * rknpu_i8_weights_pack_gw(rknpu_i8_ctx * ctx, int m, int k, int n, const int8_t * weights, int group) {
    return reinterpret_cast<rknpu_i8_weights *>(rocket_i8_weights_pack_gw(
            reinterpret_cast<rocket_i8_ctx *>(ctx), m, k, n, weights, group));
}

void rknpu_i8_weights_free(rknpu_i8_ctx * ctx, rknpu_i8_weights * weights) {
    rocket_i8_weights_free(reinterpret_cast<rocket_i8_ctx *>(ctx), reinterpret_cast<rocket_i8_weights *>(weights));
}

int rknpu_matmul_i8_prepacked(rknpu_i8_ctx * ctx, int m, int k, int n, const int8_t * input,
        int32_t * output, rknpu_i8_weights * weights) {
    return rocket_matmul_int8_prepacked(reinterpret_cast<rocket_i8_ctx *>(ctx), m, k, n, input,
            output, reinterpret_cast<rocket_i8_weights *>(weights));
}

int rknpu_matmul_i8_groupwise_transposed(rknpu_i8_ctx * ctx, int m, int k, int n, const int8_t * input,
        const float * input_scales, const float * weight_scales, float * output, rknpu_i8_weights * weights) {
    return rocket_matmul_int8_prepacked_gw_transposed(reinterpret_cast<rocket_i8_ctx *>(ctx), m, k, n, input,
            input_scales, weight_scales, output, reinterpret_cast<rocket_i8_weights *>(weights));
}

bool rknpu_i4_decode_supported(void) {
    return rocket_i4_ctx_create_decode != nullptr;
}

rknpu_i4_ctx * rknpu_i4_ctx_create_decode(void) {
    return rocket_i4_ctx_create_decode ? reinterpret_cast<rknpu_i4_ctx *>(rocket_i4_ctx_create_decode()) : nullptr;
}

void rknpu_i4_ctx_free(rknpu_i4_ctx * ctx) {
    rocket_i4_ctx_free(reinterpret_cast<rocket_i4_ctx *>(ctx));
}

rknpu_i4_weights * rknpu_i4_weights_pack(rknpu_i4_ctx * ctx, int m, int k, int n, const int8_t * weights) {
    return reinterpret_cast<rknpu_i4_weights *>(rocket_i4_weights_pack(reinterpret_cast<rocket_i4_ctx *>(ctx), m, k, n, weights));
}

void rknpu_i4_weights_free(rknpu_i4_ctx * ctx, rknpu_i4_weights * weights) {
    rocket_i4_weights_free(reinterpret_cast<rocket_i4_ctx *>(ctx), reinterpret_cast<rocket_i4_weights *>(weights));
}

int rknpu_matmul_i4_prepacked(rknpu_i4_ctx * ctx, int m, int k, int n, const int8_t * input,
        int32_t * output, rknpu_i4_weights * weights) {
    return rocket_matmul_int4_prepacked(reinterpret_cast<rocket_i4_ctx *>(ctx), m, k, n, input,
            output, reinterpret_cast<rocket_i4_weights *>(weights));
}

bool rknpu_f16_stream_supported(void) {
    return rocket_stream_create_npu != nullptr;
}

bool rknpu_f16_k_accumulation_enabled(void) {
    const char * setting = std::getenv("ROCKET_KACC");
    return setting ? std::atoi(setting) != 0 : !std::getenv("ROCKET_NO_KACC");
}

bool rknpu_f16_prepack_supported(void) {
    return rocket_stream_pack_weights && rocket_stream_free_weights && rocket_matmul_fp16_stream_prepacked;
}

rknpu_f16_stream * rknpu_f16_stream_create(int threads) {
    return rocket_stream_create_npu ? reinterpret_cast<rknpu_f16_stream *>(rocket_stream_create_npu(threads)) : nullptr;
}

void rknpu_f16_stream_free(rknpu_f16_stream * stream) {
    rocket_stream_free(reinterpret_cast<rocket_stream *>(stream));
}

rknpu_f16_weights * rknpu_f16_weights_pack(rknpu_f16_stream * stream, int max_m, int k, int n,
        const void * weights, size_t * remaining) {
    if (!rknpu_f16_prepack_supported()) return nullptr;
    return reinterpret_cast<rknpu_f16_weights *>(rocket_stream_pack_weights(
            reinterpret_cast<rocket_stream *>(stream), max_m, k, n, static_cast<const _Float16 *>(weights), remaining));
}

void rknpu_f16_weights_free(rknpu_f16_stream * stream, rknpu_f16_weights * weights) {
    if (rocket_stream_free_weights) {
        rocket_stream_free_weights(reinterpret_cast<rocket_stream *>(stream), reinterpret_cast<rocket_weights *>(weights));
    }
}

int rknpu_matmul_f16_stream(rknpu_f16_stream * stream, int m, int k, int n,
        const void * input, const void * weights, void * output) {
    return rocket_matmul_fp16_stream(reinterpret_cast<rocket_stream *>(stream), m, k, n,
            static_cast<const _Float16 *>(input), static_cast<const _Float16 *>(weights), static_cast<_Float16 *>(output));
}

int rknpu_matmul_f16_prepacked(rknpu_f16_stream * stream, int m, int k, int n,
        const void * input, void * output, rknpu_f16_weights * weights) {
    if (!rocket_matmul_fp16_stream_prepacked) return -ENOTSUP;
    return rocket_matmul_fp16_stream_prepacked(reinterpret_cast<rocket_stream *>(stream), m, k, n,
            static_cast<const _Float16 *>(input), static_cast<_Float16 *>(output), reinterpret_cast<rocket_weights *>(weights));
}
