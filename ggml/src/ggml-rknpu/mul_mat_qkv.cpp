#include "rknpu-impl.h"

#include "ggml-backend-impl.h"
#include "ggml-quants.h"

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>


namespace {

constexpr int width = 2048;
constexpr int q_columns = 2048, kv_columns = 256;
constexpr int columns = q_columns + 2 * kv_columns;
constexpr int packed_columns = 2 * columns;
constexpr int slice_columns = (packed_columns + 95) / 96 * 32;
constexpr int radix = 256, digit_limit = 127 * radix + 127;
constexpr size_t program_words = 256;
constexpr size_t input_bytes = 2 * width;
constexpr size_t output_bytes = 2 * packed_columns * sizeof(int32_t);

float split_row(const float * row, int8_t * high, int8_t * low) {
    float32x4_t maxima = vdupq_n_f32(0);
    for (int i = 0; i < width; i += 4) {
        maxima = vmaxq_f32(maxima, vabsq_f32(vld1q_f32(row + i)));
    }
    const float peak = vmaxvq_f32(maxima);
    if (!std::isfinite(peak)) return 0.0f;
    const float scale = peak > 0 ? std::max(peak / digit_limit, std::numeric_limits<float>::min()) : 1.0f;
    const float32x4_t inverse = vdupq_n_f32(1.0f / scale);
    const int32x4_t half_radix = vdupq_n_s32(radix / 2);
    const int32x4_t min = vdupq_n_s32(-digit_limit), max = vdupq_n_s32(digit_limit);
    for (int i = 0; i < width; i += 8) {
        const auto a = vmaxq_s32(min, vminq_s32(max, vcvtaq_s32_f32(vmulq_f32(vld1q_f32(row + i), inverse))));
        const auto b = vmaxq_s32(min, vminq_s32(max, vcvtaq_s32_f32(vmulq_f32(vld1q_f32(row + i + 4), inverse))));
        const auto high_a = vshrq_n_s32(vaddq_s32(a, half_radix), 8);
        const auto high_b = vshrq_n_s32(vaddq_s32(b, half_radix), 8);
        const auto low_a = vsubq_s32(a, vshlq_n_s32(high_a, 8));
        const auto low_b = vsubq_s32(b, vshlq_n_s32(high_b, 8));
        vst1_s8(high + i, vmovn_s16(vcombine_s16(vmovn_s32(high_a), vmovn_s32(high_b))));
        vst1_s8(low + i, vmovn_s16(vcombine_s16(vmovn_s32(low_a), vmovn_s32(low_b))));
    }
    return scale;
}

static bool round_q8_0_input(const float * input, float * row) {
    for (int block = 0; block < width; block += QK8_0) {
        std::array<float32x4_t, QK8_0 / 4> values;
        float32x4_t maxima = vdupq_n_f32(0);
        for (size_t lane = 0; lane < values.size(); ++lane) {
            values[lane] = vld1q_f32(input + block + lane * 4);
            maxima = vmaxq_f32(maxima, vabsq_f32(values[lane]));
        }
        const float peak = vmaxvq_f32(maxima);
        if (!std::isfinite(peak)) return false;
        const float scale = peak / 127.0f;
        const float inverse = scale ? 1.0f / scale : 0.0f;
        if (!std::isfinite(inverse)) return false;
        const float stored_scale = ggml_fp16_to_fp32(ggml_fp32_to_fp16(scale));
        for (size_t lane = 0; lane < values.size(); ++lane) {
            const auto codes = vcvtaq_s32_f32(vmulq_n_f32(values[lane], inverse));
            vst1q_f32(row + block + lane * 4, vmulq_n_f32(vcvtq_f32_s32(codes), stored_scale));
        }
    }
    return true;
}

std::unique_ptr<rknpu_qkv_weight> pack_qkv(rknpu_buffer & context, ggml_tensor * const * ops,
        std::array<const void *, 2> extra) {
    auto packed = std::make_unique<rknpu_qkv_weight>();
    const int fd = context.qkv_fd;
    packed->fd = fd;
    packed->extra = extra;
    packed->scales.resize(columns);
    if (rknpu_buffer_alloc(fd, packed->tasks.size() * program_words * sizeof(uint64_t), &packed->commands) ||
            rknpu_buffer_begin_cpu(fd, &packed->commands, 1, 0)) {
        return nullptr;
    }
    for (size_t core = 0; core < packed->weights.size(); ++core) {
        const int first = core * slice_columns;
        const int count = std::min(slice_columns, packed_columns - first);
        auto & weights = packed->weights[core];
        if (rknpu_buffer_alloc(fd, size_t(count) * width + RKNPU_DMA_PADDING, &weights) ||
                rknpu_buffer_begin_cpu(fd, &weights, 1, 0)) {
            return nullptr;
        }
    }

    std::array<float, width> row;
    std::array<int8_t, width> high, low;
    int column = 0;
    for (int i = 0; i < 3; ++i) {
        const auto * blocks = static_cast<const block_q8_0 *>(ops[i]->src[0]->data);
        for (int c = 0; c < ops[i]->ne[0]; ++c, ++column) {
            dequantize_row_q8_0(blocks + size_t(c) * (width / QK8_0), row.data(), width);
            packed->scales[column] = split_row(row.data(), high.data(), low.data());
            if (packed->scales[column] == 0.0f) {
                return nullptr;
            }
            for (int digit = 0; digit < 2; ++digit) {
                const int n = column + digit * columns;
                auto * slice = static_cast<int8_t *>(packed->weights[n / slice_columns].ptr);
                const auto & codes = digit == 0 ? high : low;
                for (int k = 0; k < width; k += 32) {
                    std::memcpy(slice + rknpu_weight_offset_i8(width, n % slice_columns + 1, k + 1), codes.data() + k, 32);
                }
            }
        }
    }

    for (size_t core = 0; core < packed->tasks.size(); ++core) {
        const int first = core * slice_columns;
        rknpu_matmul_program params{};
        params.m = 2;
        params.k = width;
        params.n = std::min(slice_columns, packed_columns - first);
        params.input = { context.qkv_input.dma_address, RKNPU_TYPE_I8, RKNPU_LAYOUT_CUBE, 0 };
        params.weights = { packed->weights[core].dma_address, RKNPU_TYPE_I8, RKNPU_LAYOUT_PACKED_WEIGHTS, 0 };
        params.output = { context.qkv_output.dma_address + size_t(first) * 2 * sizeof(int32_t), RKNPU_TYPE_I32, RKNPU_LAYOUT_CUBE, 0 };
        params.commands = { static_cast<uint64_t *>(packed->commands.ptr) + core * program_words, program_words, 0 };
        if (rknpu_encode_matmul(&params)) {
            return nullptr;
        }
        packed->tasks[core] = {static_cast<uint32_t>(packed->commands.dma_address + core * program_words * sizeof(uint64_t)),
                params.commands.word_count};
        if (rknpu_buffer_end_cpu(fd, &packed->weights[core])) {
            return nullptr;
        }
    }
    if (rknpu_buffer_end_cpu(fd, &packed->commands)) {
        return nullptr;
    }
    return packed;
}

} // namespace

rknpu_qkv_weight::~rknpu_qkv_weight() {
    rknpu_buffer_free(fd, &commands);
    for (auto & weight : weights) {
        rknpu_buffer_free(fd, &weight);
    }
}

bool rknpu_mul_mat_qkv(ggml_tensor * const * ops, _Float16 * rope_input) {
    const auto * weight = ops[0]->src[0];
    if (weight->ne[0] != width || ops[0]->ne[0] != q_columns || ops[1]->ne[0] != kv_columns ||
            ops[2]->ne[0] != kv_columns || !rknpu_submit_parallel_supported()) {
        return false;
    }
    auto & context = *static_cast<rknpu_buffer *>(weight->buffer->context);
    const std::lock_guard<std::mutex> lock(context.mutex);
    if (context.qkv_fd < 0) {
        context.qkv_fd = rknpu_device_open();
    }
    const int fd = context.qkv_fd;
    if (fd < 0 || rknpu_buffer_ensure(fd, &context.qkv_input, input_bytes + RKNPU_DMA_PADDING) < 0 ||
            rknpu_buffer_ensure(fd, &context.qkv_output, output_bytes + RKNPU_DMA_PADDING) < 0) {
        return false;
    }

    const std::array<const void *, 2> extra{ops[1]->src[0]->data, ops[2]->src[0]->data};
    auto packed = context.qkv_weights.find(weight->data);
    if (packed != context.qkv_weights.end() && packed->second->extra != extra) {
        context.qkv_weights.erase(packed);
        packed = context.qkv_weights.end();
    }
    if (packed == context.qkv_weights.end()) {
        // Release the same weights packed for prefill before reserving the larger decode layout.
        for (int i = 0; i < 3; ++i) {
            context.erase_prefill_weight(ops[i]->src[0]->data);
        }
        auto weights = pack_qkv(context, ops, extra);
        while (!weights && context.reclaim_prefill_weights()) {
            weights = pack_qkv(context, ops, extra);
        }
        if (!weights) {
            return false;
        }
        packed = context.qkv_weights.emplace(weight->data, std::move(weights)).first;
    }

    // Preserve the input's Q8_0 block quantization before splitting the two INT8 digits.
    std::array<float, width> row;
    std::array<int8_t, width> high, low;
    if (!round_q8_0_input(static_cast<const float *>(ops[0]->src[1]->data), row.data())) {
        return false;
    }
    const float input_scale = split_row(row.data(), high.data(), low.data());
    if (input_scale == 0.0f) {
        return false;
    }
    auto * input = static_cast<int8_t *>(context.qkv_input.ptr);
    for (int k = 0; k < width; k += 16) {
        std::memcpy(input + 2 * k, high.data() + k, 16);
        std::memcpy(input + 2 * k + 16, low.data() + k, 16);
    }
    const rknpu_buffer_range input_range{0, input_bytes}, output_range{0, output_bytes};
    if (rknpu_buffer_end_cpu_ranges(fd, &context.qkv_input, &input_range, 1) ||
            rknpu_submit_parallel(fd, packed->second->tasks.data(), packed->second->tasks.size()) ||
            rknpu_buffer_begin_cpu_ranges(fd, &context.qkv_output, &output_range, 1, 2000000000LL)) {
        return false;
    }

    const auto * sums = static_cast<const int32_t *>(context.qkv_output.ptr);
    int column = 0;
    for (int i = 0; i < 3; ++i) {
        auto * output = static_cast<float *>(ops[i]->data);
        for (int c = 0; c < ops[i]->ne[0]; c += 4, column += 4) {
            const auto * high = sums + 2 * column;
            const auto * low = high + 2 * columns;
            const auto hh = vld1q_s32(high);
            const auto cross = vaddq_s32(vld1q_s32(high + 4), vld1q_s32(low));
            const auto ll = vld1q_s32(low + 4);
            auto a = vaddw_s32(vmull_n_s32(vget_low_s32(hh), radix * radix), vget_low_s32(ll));
            auto b = vaddw_high_s32(vmull_high_n_s32(hh, radix * radix), ll);
            a = vmlal_n_s32(a, vget_low_s32(cross), radix);
            b = vmlal_high_n_s32(b, cross, radix);
            const auto combined = vcombine_f32(vcvt_f32_f64(vcvtq_f64_s64(a)), vcvt_f32_f64(vcvtq_f64_s64(b)));
            const auto gain = vmulq_n_f32(vld1q_f32(packed->second->scales.data() + column), input_scale);
            const auto result = vmulq_f32(combined, gain);
            vst1q_f32(output + c, result);
            if (rope_input && i < 2) {
                vst1_u16(reinterpret_cast<uint16_t *>(rope_input), vreinterpret_u16_f16(vcvt_f16_f32(result)));
                rope_input += 4;
            }
        }
    }
    return true;
}
