#include "rknpu_api.h"
#include "native-list.h"

#include <npu_activation.h>
#include <npu_matmul.h>
#include <rocket_activation.h>
#include <rocket_matmul.h>
#include <rocket_pool.h>
#include <rocket_reduce.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <new>
#include <memory>

struct rocket_exp_batch;
extern "C" {
rocket_exp_batch * rocket_exp_batch_create(int fd) __attribute__((weak));
void rocket_exp_batch_free(rocket_exp_batch * batch) __attribute__((weak));
int rocket_exp_batch_run(rocket_exp_batch * batch, const _Float16 * input, _Float16 * output, int count) __attribute__((weak));
int rocket_exp_batch_run_av(rocket_exp_batch * batch, const _Float16 * input, rocket_mm_batch * matmul,
        int rows, int keys, int columns, int heads, const _Float16 * const * values, _Float16 * const * outputs) __attribute__((weak));
}

rknpu_f16_matmul_batch * rknpu_f16_matmul_batch_create(int fd) {
    return reinterpret_cast<rknpu_f16_matmul_batch *>(rocket_mm_batch_create(fd));
}

void rknpu_f16_matmul_batch_free(rknpu_f16_matmul_batch * batch) {
    rocket_mm_batch_free(reinterpret_cast<rocket_mm_batch *>(batch));
}

int rknpu_f16_matmul_batch_run(rknpu_f16_matmul_batch * batch, int m, int k, int n, int count,
        const void * const * inputs, const void * const * weights, void * const * outputs) {
    if (count <= 0) return -EINVAL;
    rknpu_native_list<const _Float16 *, 2> a(count), b(count);
    rknpu_native_list<_Float16 *, 2> c(count);
    if (!a.data() || !b.data() || !c.data()) return -ENOMEM;
    for (int i = 0; i < count; ++i) {
        a[i] = static_cast<const _Float16 *>(inputs[i]);
        b[i] = static_cast<const _Float16 *>(weights[i]);
        c[i] = static_cast<_Float16 *>(outputs[i]);
    }
    return rocket_mm_batch_run(reinterpret_cast<rocket_mm_batch *>(batch), m, k, n, count, a.data(), b.data(), c.data());
}

rknpu_f16_exp_batch * rknpu_f16_exp_batch_create(int fd) {
    if (!rocket_exp_batch_create || !rocket_exp_batch_run || !rocket_exp_batch_free) return nullptr;
    return reinterpret_cast<rknpu_f16_exp_batch *>(rocket_exp_batch_create(fd));
}

void rknpu_f16_exp_batch_free(rknpu_f16_exp_batch * batch) {
    if (rocket_exp_batch_free) rocket_exp_batch_free(reinterpret_cast<rocket_exp_batch *>(batch));
}

int rknpu_f16_exp_batch_run(rknpu_f16_exp_batch * batch, const void * input, void * output, int count) {
    if (!rocket_exp_batch_run) return -ENOTSUP;
    return rocket_exp_batch_run(reinterpret_cast<rocket_exp_batch *>(batch),
            static_cast<const _Float16 *>(input), static_cast<_Float16 *>(output), count);
}

bool rknpu_f16_exp_matmul_supported(void) {
    return rocket_exp_batch_run_av != nullptr;
}

int rknpu_f16_exp_batch_matmul(rknpu_f16_exp_batch * batch, const void * input, rknpu_f16_matmul_batch * matmul,
        int rows, int keys, int columns, int heads, const void * const * values, void * const * outputs) {
    if (!rocket_exp_batch_run_av) return -ENOTSUP;
    if (heads <= 0) return -EINVAL;
    rknpu_native_list<const _Float16 *, 2> v(heads);
    rknpu_native_list<_Float16 *, 2> c(heads);
    if (!v.data() || !c.data()) return -ENOMEM;
    for (int i = 0; i < heads; ++i) {
        v[i] = static_cast<const _Float16 *>(values[i]);
        c[i] = static_cast<_Float16 *>(outputs[i]);
    }
    return rocket_exp_batch_run_av(reinterpret_cast<rocket_exp_batch *>(batch), static_cast<const _Float16 *>(input),
            reinterpret_cast<rocket_mm_batch *>(matmul), rows, keys, columns, heads, v.data(), c.data());
}

bool rknpu_pool_supported(void) {
    return rocket_pool_npu_supported();
}

int rknpu_avg_pool_plan(int channels, int height, int width) {
    return rocket_global_avgpool_plan(channels, height, width);
}

int rknpu_avg_pool_f16(int fd, int channels, int height, int width, const void * input, void * output) {
    return rocket_global_avgpool_fp16(fd, channels, height, width,
            static_cast<const _Float16 *>(input), static_cast<_Float16 *>(output));
}

int rknpu_max_pool_f16(int fd, int channels, int height, int width, const void * input, void * output) {
    return rocket_global_maxpool_fp16(fd, channels, height, width,
            static_cast<const _Float16 *>(input), static_cast<_Float16 *>(output));
}

int rknpu_min_pool_f16(int fd, int channels, int height, int width, const void * input, void * output) {
    return rocket_global_minpool_fp16(fd, channels, height, width,
            static_cast<const _Float16 *>(input), static_cast<_Float16 *>(output));
}

static int native_activation(rknpu_activation kind) {
    switch (kind) {
        case RKNPU_ACT_SIGMOID:    return ROCKET_ACTIVATION_SIGMOID;
        case RKNPU_ACT_RSQRT:      return ROCKET_ACTIVATION_RSQRT;
        case RKNPU_ACT_RECIPROCAL: return ROCKET_ACTIVATION_RECIPROCAL;
        case RKNPU_ACT_EXP:        return ROCKET_ACTIVATION_EXP;
        default: return -EINVAL;
    }
}

static bool view_iova(rknpu_buffer_view view, size_t bytes, uint32_t & iova) {
    const auto * buffer = view.buffer;
    if (!buffer || !buffer->handle || view.offset_bytes > buffer->size || bytes > buffer->size - view.offset_bytes ||
            buffer->dma_address > UINT32_MAX || view.offset_bytes > UINT32_MAX - buffer->dma_address) return false;
    const uint32_t address = buffer->dma_address + view.offset_bytes;
    if (address % 16 || bytes - 1 > UINT32_MAX - address) return false;
    iova = address;
    return true;
}

int rknpu_tensor_bytes(rknpu_tensor_view view, size_t * bytes) {
    if (!bytes) return -EINVAL;
    *bytes = 0;
    if (!view.rows || !view.columns || (view.type != RKNPU_TYPE_F16 && view.type != RKNPU_TYPE_F32)) return -EINVAL;
    const size_t element_size = view.type == RKNPU_TYPE_F16 ? 2 : 4;
    const size_t row_bytes = size_t(view.columns) * element_size;
    if (view.layout == RKNPU_LAYOUT_ROW_MAJOR) {
        if (view.row_stride_bytes < row_bytes || view.row_stride_bytes % element_size ||
                size_t(view.rows - 1) > (SIZE_MAX - row_bytes) / view.row_stride_bytes) return -EINVAL;
        *bytes = size_t(view.rows - 1) * view.row_stride_bytes + row_bytes;
        return 0;
    }
    if (view.row_stride_bytes) return -EINVAL;
    size_t rows = view.rows, columns = view.columns;
    if (view.layout == RKNPU_LAYOUT_CUBE) {
        const size_t block = 16 / element_size;
        columns = (columns + block - 1) / block * block;
    } else if (view.layout == RKNPU_LAYOUT_PACKED_WEIGHTS && view.type == RKNPU_TYPE_F16) {
        rows = (rows + 15) / 16 * 16;
        columns = (columns + 31) / 32 * 32;
    } else {
        return -EINVAL;
    }
    if (rows > SIZE_MAX / element_size / columns) return -EOVERFLOW;
    *bytes = rows * columns * element_size;
    return 0;
}

static bool tensor_iova(rknpu_tensor_view view, uint32_t & iova, size_t & bytes) {
    return rknpu_tensor_bytes(view, &bytes) == 0 && view_iova(view.storage, bytes, iova);
}

static bool ranges_overlap(uint64_t a, size_t a_bytes, uint64_t b, size_t b_bytes) {
    return a <= b ? b - a < a_bytes : a - b < b_bytes;
}

static int f16_matmul_program(const rknpu_f16_matmul & matmul, rknpu_matmul_program & program) {
    const auto & a = matmul.input;
    const auto & b = matmul.weights;
    const auto & c = matmul.output;
    if (!a.rows || !a.columns || !b.rows || b.columns != a.columns || c.rows != a.rows || c.columns != b.rows ||
            a.type != RKNPU_TYPE_F16 || b.type != RKNPU_TYPE_F16 ||
            (c.type != RKNPU_TYPE_F16 && c.type != RKNPU_TYPE_F32)) return -EINVAL;
    program.m = a.rows;
    program.k = a.columns;
    program.n = b.rows;
    program.input = { 0, a.type, a.layout, a.row_stride_bytes };
    program.weights = { 0, b.type, b.layout, b.row_stride_bytes };
    program.output = { 0, c.type, c.layout, c.row_stride_bytes };
    return 0;
}

int rknpu_plan_f16_matmul(const rknpu_f16_matmul * matmul, rknpu_matmul_tile * tile) {
    if (!tile) return -EINVAL;
    *tile = {};
    if (!matmul) return -EINVAL;
    rknpu_matmul_program program{};
    const int status = f16_matmul_program(*matmul, program);
    return status ? status : rknpu_plan_matmul(&program, tile);
}

int rknpu_encode_f16_matmul(rknpu_command_buffer * commands, const rknpu_f16_matmul * matmul) {
    if (!commands) return -EINVAL;
    commands->word_count = 0;
    if (!matmul) return -EINVAL;
    rknpu_matmul_program program{};
    const int status = f16_matmul_program(*matmul, program);
    if (status) return status;
    if (program.m % 4 || program.k % 32 || program.n % 16) return -EINVAL;

    uint32_t a, b, c;
    size_t a_bytes, b_bytes, c_bytes;
    if (!tensor_iova(matmul->input, a, a_bytes) || !tensor_iova(matmul->weights, b, b_bytes) ||
            !tensor_iova(matmul->output, c, c_bytes) ||
            ranges_overlap(a, a_bytes, c, c_bytes) || ranges_overlap(b, b_bytes, c, c_bytes)) return -EINVAL;
    program.input.iova = a;
    program.weights.iova = b;
    program.output.iova = c;
    program.commands = *commands;
    const int encoded = rknpu_encode_matmul(&program);
    if (!encoded) commands->word_count = program.commands.word_count;
    return encoded;
}

int rknpu_pack_f16_matmul_batch(bool chained, rknpu_buffer_object * commands,
        const rknpu_f16_matmul * matmuls, uint32_t count, rknpu_task * tasks, uint32_t task_capacity) {
    constexpr size_t slot = RKNPU_F16_MATMUL_SLOT_WORDS;
    if (!commands || !commands->ptr || !matmuls || !tasks || !count) return -EINVAL;
    if (count > task_capacity || count > commands->size / sizeof(uint64_t) / slot) return -ENOSPC;
    const size_t command_bytes = size_t(count) * slot * sizeof(uint64_t);
    uint32_t command_iova;
    if (!view_iova({commands, 0}, command_bytes, command_iova)) return -EINVAL;
    for (uint32_t i = 0; i < count; ++i) {
        const auto & matmul = matmuls[i];
        for (const auto & view : {matmul.input, matmul.weights, matmul.output}) {
            uint32_t iova;
            size_t bytes;
            if (!tensor_iova(view, iova, bytes) || ranges_overlap(command_iova, command_bytes, iova, bytes)) return -EINVAL;
        }
    }
    uint64_t words[2][slot];
    rknpu_command_buffer program[2] = { {words[0], slot, 0}, {words[1], slot, 0} };
    int status = rknpu_encode_f16_matmul(&program[0], &matmuls[0]);
    if (status) return status;
    for (uint32_t i = 0; i < count; ++i) {
        const auto & current = program[i % 2];
        const size_t offset = size_t(i) * slot;
        if (chained) {
            const bool last = i + 1 == count;
            auto & next = program[1 - i % 2];
            if (!last) {
                status = rknpu_encode_f16_matmul(&next, &matmuls[i + 1]);
                if (status) return status;
            }
            status = rknpu_chain_pack_at(commands, &tasks[i], offset, last ? offset : offset + slot,
                    current.data, current.word_count, last ? 0 : next.word_count);
        } else {
            status = rknpu_chain_pack(false, commands, &tasks[i], i, false, current.data, current.word_count, slot);
            if (!status && i + 1 < count) status = rknpu_encode_f16_matmul(&program[1 - i % 2], &matmuls[i + 1]);
        }
        if (status) return status;
    }
    return 0;
}

static size_t f16_offset(rknpu_tensor_view view, uint32_t row, uint32_t column) {
    switch (view.layout) {
        case RKNPU_LAYOUT_ROW_MAJOR: return size_t(row) * view.row_stride_bytes + size_t(column) * 2;
        case RKNPU_LAYOUT_CUBE: return ((size_t(column / 8) * view.rows + row) * 8 + column % 8) * 2;
        case RKNPU_LAYOUT_PACKED_WEIGHTS: {
            const size_t k = (size_t(view.columns) + 31) / 32 * 32;
            return ((row / 16) * 16 * k + size_t(column / 32) * 16 * 32 + row % 16 * 32 + column % 32) * 2;
        }
        default: return 0;
    }
}

static bool f16_region_fits(rknpu_tensor_view view, uint32_t row, uint32_t column, uint32_t rows, uint32_t columns) {
    return rows && columns && row <= view.rows && column <= view.columns &&
            rows <= view.rows - row && columns <= view.columns - column;
}

static rknpu_buffer_range f16_region_range(rknpu_tensor_view view, uint32_t row, uint32_t column, uint32_t rows, uint32_t columns) {
    const size_t first = f16_offset(view, row, column);
    const size_t last = f16_offset(view, row + rows - 1, column + columns - 1);
    return { view.storage.offset_bytes + first, last - first + 2 };
}

int rknpu_upload_f16(int fd, rknpu_tensor_view dst, uint32_t row, uint32_t column,
        const void * src, size_t src_stride_bytes, uint32_t rows, uint32_t columns, bool transpose) {
    uint32_t iova;
    size_t bytes;
    const uint32_t dst_rows = transpose ? columns : rows;
    const uint32_t dst_columns = transpose ? rows : columns;
    if (!src || dst.type != RKNPU_TYPE_F16 || !tensor_iova(dst, iova, bytes) ||
            !dst.storage.buffer->ptr || !f16_region_fits(dst, row, column, dst_rows, dst_columns)) return -EINVAL;
    const size_t row_bytes = size_t(columns) * 2;
    if (src_stride_bytes < row_bytes || size_t(rows - 1) > (SIZE_MAX - row_bytes) / src_stride_bytes) return -EINVAL;
    auto * target = static_cast<char *>(dst.storage.buffer->ptr) + dst.storage.offset_bytes;
    const auto * source = static_cast<const char *>(src);
    if (ranges_overlap(reinterpret_cast<uintptr_t>(target), bytes, reinterpret_cast<uintptr_t>(source),
            size_t(rows - 1) * src_stride_bytes + row_bytes)) return -EINVAL;

    const auto range = f16_region_range(dst, row, column, dst_rows, dst_columns);
    auto buffer = *dst.storage.buffer;
    const int status = rknpu_buffer_begin_cpu_ranges(fd, &buffer, &range, 1, 2000000000);
    if (status) return status;
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < columns; ++j) {
            const size_t dst_offset = f16_offset(dst, row + (transpose ? j : i), column + (transpose ? i : j));
            std::memcpy(target + dst_offset, source + size_t(i) * src_stride_bytes + size_t(j) * 2, 2);
        }
    }
    return rknpu_buffer_end_cpu_ranges(fd, &buffer, &range, 1);
}

int rknpu_repack_f16(int fd, rknpu_tensor_view dst, uint32_t dst_row, uint32_t dst_column,
        rknpu_tensor_view src, uint32_t src_row, uint32_t src_column, uint32_t rows, uint32_t columns, bool transpose) {
    uint32_t dst_iova, src_iova;
    size_t dst_bytes, src_bytes;
    const uint32_t dst_rows = transpose ? columns : rows;
    const uint32_t dst_columns = transpose ? rows : columns;
    if (dst.type != RKNPU_TYPE_F16 || src.type != RKNPU_TYPE_F16 ||
            !tensor_iova(dst, dst_iova, dst_bytes) || !tensor_iova(src, src_iova, src_bytes) ||
            !dst.storage.buffer->ptr || !src.storage.buffer->ptr ||
            ranges_overlap(dst_iova, dst_bytes, src_iova, src_bytes) ||
            !f16_region_fits(dst, dst_row, dst_column, dst_rows, dst_columns) ||
            !f16_region_fits(src, src_row, src_column, rows, columns)) return -EINVAL;
    const auto * source = static_cast<const char *>(src.storage.buffer->ptr) + src.storage.offset_bytes;
    auto * target = static_cast<char *>(dst.storage.buffer->ptr) + dst.storage.offset_bytes;
    const auto read = f16_region_range(src, src_row, src_column, rows, columns);
    const auto write = f16_region_range(dst, dst_row, dst_column, dst_rows, dst_columns);
    auto src_buffer = *src.storage.buffer;
    auto dst_buffer = *dst.storage.buffer;
    int status = rknpu_buffer_begin_cpu_ranges(fd, &src_buffer, &read, 1, 2000000000);
    if (status) return status;
    status = rknpu_buffer_begin_cpu_ranges(fd, &dst_buffer, &write, 1, 2000000000);
    if (!status) {
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t column = 0; column < columns; ++column) {
                const size_t dst_offset = f16_offset(dst, dst_row + (transpose ? column : row),
                        dst_column + (transpose ? row : column));
                std::memcpy(target + dst_offset, source + f16_offset(src, src_row + row, src_column + column), 2);
            }
        }
        status = rknpu_buffer_end_cpu_ranges(fd, &dst_buffer, &write, 1);
    }
    const int end = rknpu_buffer_end_cpu_ranges(fd, &src_buffer, &read, 1);
    return status ? status : end;
}

int rknpu_matmul_f16_precise(int fd, int m, int k, int n, const void * input, const void * weights,
        void * output, rknpu_data_type output_type) {
    if (m <= 0 || k <= 0 || n <= 0 || !input || !weights || !output ||
            (output_type != RKNPU_TYPE_F16 && output_type != RKNPU_TYPE_F32)) return -EINVAL;
    rknpu_matmul_program program{};
    program.m = m;
    program.k = k;
    program.n = n;
    program.input.type = program.weights.type = RKNPU_TYPE_F16;
    program.weights.layout = RKNPU_LAYOUT_PACKED_WEIGHTS;
    program.output.type = RKNPU_TYPE_F32;
    rknpu_matmul_tile tile;
    const int plan = rknpu_plan_matmul(&program, &tile);
    if (plan < 0) return plan;
    const auto * a = static_cast<const _Float16 *>(input);
    const auto * b = static_cast<const _Float16 *>(weights);
    if (output_type == RKNPU_TYPE_F32) return rocket_matmul_fp16_f32out(fd, m, k, n, a, b, static_cast<float *>(output));

    const size_t count = size_t(m) * n;
    std::unique_ptr<float[]> sums(new (std::nothrow) float[count]);
    if (!sums) return -ENOMEM;
    const int status = rocket_matmul_fp16_f32out(fd, m, k, n, a, b, sums.get());
    if (!status) std::copy_n(sums.get(), count, static_cast<_Float16 *>(output));
    return status;
}

template <size_t Capacity>
static int copy_commands(rknpu_command_buffer & commands, const uint64_t (&words)[Capacity], uint32_t count) {
    if (!count || count > Capacity) return -EIO;
    if (count > commands.capacity_words) return -ENOSPC;
    std::copy_n(words, count, commands.data);
    commands.word_count = count;
    return 0;
}

int rknpu_encode_activation_f16(rknpu_command_buffer * commands, rknpu_activation kind, rknpu_buffer_view input,
        rknpu_buffer_view output, uint32_t elements) {
    if (!commands) return -EINVAL;
    commands->word_count = 0;
    if (!commands->data || !elements || elements % 8 || elements > 32768) return -EINVAL;
    const size_t bytes = elements * sizeof(uint16_t);
    uint32_t input_iova, output_iova;
    if (!view_iova(input, bytes, input_iova) || !view_iova(output, bytes, output_iova) ||
            (input_iova <= output_iova ? output_iova - input_iova : input_iova - output_iova) < bytes) return -EINVAL;

    const int activation = native_activation(kind);
    if (activation < 0) return activation;
    uint16_t lut[1026];
    lut_epilogue_t ep{};
    if (kind == RKNPU_ACT_SIGMOID) {
        // Match the split Q0.15 sigmoid table in the host-pointer implementation.
        for (int i = 0; i < 1026; ++i) {
            const int index = i <= 512 ? i - 512 : i - 513;
            const double x = index * (32.0 / 2596.0);
            lut[i] = std::lround(32768.0 / (1.0 + std::exp(-x)));
        }
        ep.bn_mul_operand = 0x6912;
        ep.bn_alu_cfg = 0x80000000;
        ep.out_cvt_offset = 1;
        ep.out_cvt_scale = ep.out_cvt_cvt_type = 1;
        ep.out_cvt_minus_exp = 15;
        ep.lut_le_start = 0xffffc000;
        ep.lut_lo_end = 0x4000;
        ep.le_slope_scale = 23107;
        ep.le_slope_shift = 22;
        ep.le_index_select = ep.lo_index_select = 5;
    } else {
        const int status = rocket_lut_epilogue_build(activation, lut, &ep);
        if (status) return status;
    }
    uint64_t words[2048];
    lut_act_params_t native{};
    native.n = elements;
    native.input_iova = input_iova;
    native.output_iova = output_iova;
    native.lut = lut;
    native.bn_mul_operand = ep.bn_mul_operand;
    native.bn_alu_cfg = ep.bn_alu_cfg;
    native.out_cvt_offset = ep.out_cvt_offset;
    native.out_cvt_scale = ep.out_cvt_scale;
    native.out_cvt_minus_exp = ep.out_cvt_minus_exp;
    native.out_cvt_cvt_type = ep.out_cvt_cvt_type;
    native.lut_le_start = ep.lut_le_start;
    native.lut_lo_end = ep.lut_lo_end;
    native.le_slope_scale = ep.le_slope_scale;
    native.le_slope_shift = ep.le_slope_shift;
    native.lo_slope_scale = ep.lo_slope_scale;
    native.lo_slope_shift = ep.lo_slope_shift;
    native.le_index_select = ep.le_index_select;
    native.lo_index_select = ep.lo_index_select;
    native.tasks = words;
    const int status = gen_lut_activation_fp16(&native);
    return status ? status : copy_commands(*commands, words, native.task_count);
}

int rknpu_encode_global_pool_f16(rknpu_command_buffer * commands, rknpu_pool_kind kind, rknpu_buffer_view input,
        rknpu_buffer_view output, uint32_t channels, uint32_t height, uint32_t width) {
    if (!commands) return -EINVAL;
    commands->word_count = 0;
    if (!commands->data || !channels || channels > 8192 || !height || height > 16 || !width || width > 16) return -EINVAL;

    pool_params_t native{};
    switch (kind) {
        case RKNPU_POOL_AVG: {
            if (height == 1 && width == 1) return -EINVAL;
            // As in the vendor global pool, split the divisor equally to keep both reciprocals in FP16 range.
            const auto reciprocal = static_cast<_Float16>(65536.0 / std::sqrt(double(height * width)));
            uint16_t bits;
            std::memcpy(&bits, &reciprocal, sizeof(bits));
            native.method = POOL_METHOD_AVG;
            native.recip_h = native.recip_w = bits;
            break;
        }
        case RKNPU_POOL_MAX: native.method = POOL_METHOD_MAX; break;
        case RKNPU_POOL_MIN: native.method = POOL_METHOD_MIN; break;
        default: return -EINVAL;
    }
    const size_t output_bytes = ((channels + 7) / 8) * 16;
    const size_t input_bytes = output_bytes * height * width;
    if (!view_iova(input, input_bytes, native.input_iova) || !view_iova(output, output_bytes, native.output_iova) ||
            (native.input_iova <= native.output_iova ? native.output_iova - native.input_iova < input_bytes :
             native.input_iova - native.output_iova < output_bytes)) return -EINVAL;

    uint64_t words[64];
    native.c = channels;
    native.ih = native.kh = height;
    native.iw = native.kw = width;
    native.oh = native.ow = 1;
    native.stride_y = native.kh;
    native.stride_x = native.kw;
    native.tasks = words;
    const int status = gen_pool_fp16(&native);
    return status ? status : copy_commands(*commands, words, native.task_count);
}

static constexpr int binary_channels = 32;
static constexpr size_t binary_weights_bytes = binary_channels * binary_channels * sizeof(uint16_t);

int rknpu_init_f16_binary_weights(int fd, rknpu_buffer_object * weights) {
    if (!weights || weights->handle || weights->ptr) return -EINVAL;
    int status = rknpu_buffer_alloc(fd, binary_weights_bytes + RKNPU_DMA_PADDING, weights);
    if (status) return status;
    status = rknpu_buffer_begin_cpu(fd, weights, 1, 0);
    if (!status) {
        std::memset(weights->ptr, 0, weights->size);
        auto * packed = static_cast<_Float16 *>(weights->ptr);
        for (int i = 1; i <= binary_channels; ++i) {
            packed[gemm_weight_index_fp16(binary_channels, i, i)] = static_cast<_Float16>(1);
        }
        status = rknpu_buffer_end_cpu(fd, weights);
    }
    if (status) rknpu_buffer_free(fd, weights);
    return status;
}

int rknpu_encode_binary_f16(rknpu_command_buffer * commands, rknpu_f16_binary_op op, const rknpu_buffer_object * weights,
        rknpu_buffer_view a, rknpu_buffer_view b, rknpu_buffer_view output, uint32_t rows) {
    if (!commands) return -EINVAL;
    commands->word_count = 0;
    if (!commands->data || rows < 12 || rows > 1020 || rows % 4 || op < RKNPU_F16_ADD || op > RKNPU_F16_MAX) {
        return -EINVAL;
    }

    const size_t bytes = rows * binary_channels * sizeof(uint16_t);
    uint32_t a_iova, b_iova, output_iova, weights_iova;
    if (!view_iova(a, bytes, a_iova) || !view_iova(b, bytes, b_iova) || !view_iova(output, bytes, output_iova) ||
            !view_iova({weights, 0}, binary_weights_bytes, weights_iova)) return -EINVAL;
    if ((a_iova <= output_iova ? output_iova - a_iova : a_iova - output_iova) < bytes ||
            (b_iova <= output_iova ? output_iova - b_iova : b_iova - output_iova) < bytes ||
            (weights_iova <= output_iova ? output_iova - weights_iova < binary_weights_bytes :
             weights_iova - output_iova < bytes)) return -EINVAL;

    uint64_t words[256];
    gemm_params_t native{};
    native.m = rows;
    native.k = native.n = binary_channels;
    native.input_iova = a_iova;
    native.weights_iova = weights_iova;
    native.output_iova = output_iova;
    native.add_iova = b_iova;
    native.fp16_out = native.accumulate = 1;
    native.ew_mul = op == RKNPU_F16_MUL;
    native.ew_op = op == RKNPU_F16_MAX ? 2 : op == RKNPU_F16_MIN ? 3 : 0;
    native.tasks = words;
    const int status = gen_gemm_fp16(&native);
    return status ? status : copy_commands(*commands, words, native.task_count);
}

int rknpu_encode_f16_tensor_activation(rknpu_command_buffer * commands, rknpu_activation kind,
        rknpu_tensor_view input, rknpu_tensor_view output) {
    if (!commands) return -EINVAL;
    commands->word_count = 0;
    if (input.type != RKNPU_TYPE_F16 || output.type != RKNPU_TYPE_F16 ||
            input.rows != output.rows || input.columns != output.columns || input.layout != output.layout ||
            input.row_stride_bytes != output.row_stride_bytes) return -EINVAL;
    size_t bytes;
    if (rknpu_tensor_bytes(input, &bytes) || bytes / 2 > 32768) return -EINVAL;
    if ((input.layout == RKNPU_LAYOUT_ROW_MAJOR && input.row_stride_bytes != size_t(input.columns) * 2) ||
            input.layout == RKNPU_LAYOUT_PACKED_WEIGHTS) return -ENOTSUP;
    return rknpu_encode_activation_f16(commands, kind, input.storage, output.storage, bytes / 2);
}

int rknpu_encode_f16_tensor_binary(rknpu_command_buffer * commands, rknpu_f16_binary_op op,
        const rknpu_buffer_object * weights, rknpu_tensor_view a, rknpu_tensor_view b, rknpu_tensor_view output) {
    if (!commands) return -EINVAL;
    commands->word_count = 0;
    for (const auto & view : {a, b, output}) {
        if (view.type != RKNPU_TYPE_F16 || view.layout != RKNPU_LAYOUT_CUBE || view.row_stride_bytes ||
                view.rows != output.rows || view.columns != 32) return -ENOTSUP;
    }
    return rknpu_encode_binary_f16(commands, op, weights, a.storage, b.storage, output.storage, output.rows);
}

int rknpu_encode_f16_tensor_pool(rknpu_command_buffer * commands, rknpu_pool_kind kind,
        rknpu_tensor_view input, rknpu_tensor_view output, uint32_t height, uint32_t width) {
    if (!commands) return -EINVAL;
    commands->word_count = 0;
    if (input.type != RKNPU_TYPE_F16 || output.type != RKNPU_TYPE_F16 ||
            input.layout != RKNPU_LAYOUT_CUBE || output.layout != RKNPU_LAYOUT_CUBE ||
            input.row_stride_bytes || output.row_stride_bytes || input.rows != uint64_t(height) * width ||
            output.rows != 1 || input.columns != output.columns) return -EINVAL;
    return rknpu_encode_global_pool_f16(commands, kind, input.storage, output.storage, input.columns, height, width);
}

int rknpu_activate_f16(int fd, rknpu_activation kind, const void * input, void * output, int count) {
    const int activation = native_activation(kind);
    if (activation < 0) return activation;
    return rocket_activation_fp16(fd, activation, static_cast<const _Float16 *>(input), static_cast<_Float16 *>(output), count);
}

int rknpu_clip_f16(int fd, float lo, float hi, const void * input, void * output, int count) {
    return rocket_clip_fp16(fd, lo, hi, static_cast<const _Float16 *>(input), static_cast<_Float16 *>(output), count);
}

int rknpu_add_f16(int fd, const void * a, const void * b, void * output, int count) {
    return rocket_ew_add_fp16(fd, static_cast<const _Float16 *>(a), static_cast<const _Float16 *>(b),
            static_cast<_Float16 *>(output), count);
}

int rknpu_sub_f16(int fd, const void * a, const void * b, void * output, int count) {
    return rocket_ew_sub_fp16(fd, static_cast<const _Float16 *>(a), static_cast<const _Float16 *>(b),
            static_cast<_Float16 *>(output), count);
}

int rknpu_mul_f16(int fd, const void * a, const void * b, void * output, int count) {
    return rocket_ew_mul_fp16(fd, static_cast<const _Float16 *>(a), static_cast<const _Float16 *>(b),
            static_cast<_Float16 *>(output), count);
}

int rknpu_min_f16(int fd, const void * a, const void * b, void * output, int count) {
    return rocket_ew_min_fp16(fd, static_cast<const _Float16 *>(a), static_cast<const _Float16 *>(b),
            static_cast<_Float16 *>(output), count);
}

int rknpu_max_f16(int fd, const void * a, const void * b, void * output, int count) {
    return rocket_ew_max_fp16(fd, static_cast<const _Float16 *>(a), static_cast<const _Float16 *>(b),
            static_cast<_Float16 *>(output), count);
}
