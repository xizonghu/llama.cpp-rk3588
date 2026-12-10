#include "rknpu-impl.h"

#include "ggml-impl.h"
#include "int32_math.h"

#include <arm_neon.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>

static constexpr int cache_tile = 1024;
static constexpr int denominator_columns = 32;
static constexpr int head_width = 128;
static constexpr int query_heads = 16, kv_heads = 2, group_heads = query_heads / kv_heads;
static constexpr int decode_min_keys = 96;
static constexpr int decode_slots = 4096;

template <typename T>
static void rknpu_flash_pack_input(T * codes, const T * input, int rows, int width) {
    constexpr int lanes = 16 / sizeof(T);
    for (int channel = 0; channel < width; channel += lanes) {
        for (int row = 0; row < rows; ++row) {
            std::memcpy(codes + channel * rows + row * lanes,
                    input + row * width + channel, 16);
        }
    }
}

static void rknpu_flash_pack_i8_weights(int8_t * codes, const int8_t * input, int width, int columns) {
    for (int column = 0; column < columns; ++column) {
        for (int channel = 0; channel < width; channel += 32) {
            std::memcpy(codes + (column / 32) * 32 * width + channel * 32 + (column % 32) * 32,
                    input + column * width + channel, 32);
        }
    }
}

static void rknpu_flash_unpack_i8_output(const int32_t * values, int rows, int columns, int32_t * output) {
    for (int column = 0; column < columns; column += 4) {
        for (int row = 0; row < rows; ++row) {
            const int index = column * rows + row * 4;
            std::copy_n(values + index, 4, output + row * columns + column);
        }
    }
}

static bool rknpu_flash_matmul_i8(rknpu_i32_math & math, int rows, int width, int columns, const int8_t * a,
        const int8_t * b, int32_t * output) {
    rknpu_matmul_tile tile;
    if (rknpu_plan_cube_matmul(rows, width, columns, RKNPU_TYPE_I8, RKNPU_TYPE_I32, tile) < 0 ||
            tile.m != rows || tile.k != width || tile.n != columns) {
        return rknpu_matmul_i8(math.fd, rows, width, columns, a, b, output) == 0;
    }
    auto & gemm = math.gemm;
    const int fd = math.fd;
    std::array<uint64_t, 256> regs;
    constexpr size_t input_offset = sizeof(regs);
    constexpr size_t alignment = 64;
    const size_t weight_offset = GGML_PAD(input_offset + tile.input_bytes, alignment);
    const rknpu_buffer_range upload{0, weight_offset + tile.weights_bytes};
    const rknpu_buffer_range download{GGML_PAD(upload.size, alignment) + RKNPU_DMA_PADDING, tile.output_bytes};
    if (rknpu_buffer_ensure(fd, &gemm, download.offset + download.size + RKNPU_DMA_PADDING) < 0 ||
            rknpu_buffer_begin_cpu_ranges(fd, &gemm, &upload, 1, 0)) {
        return false;
    }

    auto * storage = static_cast<int8_t *>(gemm.ptr);
    rknpu_flash_pack_input(storage + input_offset, a, rows, width);
    rknpu_flash_pack_i8_weights(storage + weight_offset, b, width, columns);
    rknpu_matmul_program params{};
    params.m = rows;
    params.k = width;
    params.n = columns;
    params.input = { gemm.dma_address + input_offset, RKNPU_TYPE_I8, RKNPU_LAYOUT_CUBE, 0 };
    params.weights = { gemm.dma_address + weight_offset, RKNPU_TYPE_I8, RKNPU_LAYOUT_PACKED_WEIGHTS, 0 };
    params.output = { gemm.dma_address + download.offset, RKNPU_TYPE_I32, RKNPU_LAYOUT_CUBE, 0 };
    params.commands = { regs.data(), regs.size(), 0 };
    if (rknpu_encode_matmul(&params)) {
        return false;
    }
    std::copy_n(regs.data(), params.commands.word_count, static_cast<uint64_t *>(gemm.ptr));
    if (rknpu_buffer_end_cpu_ranges(fd, &gemm, &upload, 1)) {
        return false;
    }
    if (rknpu_submit_program(fd, &gemm, params.commands.word_count, nullptr, 0, &gemm.handle, 1, 2000) ||
            rknpu_buffer_begin_cpu_ranges(fd, &gemm, &download, 1, 2000000000LL)) {
        return false;
    }
    rknpu_flash_unpack_i8_output(reinterpret_cast<const int32_t *>(storage + download.offset),
            rows, columns, output);
    return rknpu_buffer_end_cpu_ranges(fd, &gemm, &download, 1) == 0;
}

struct rknpu_flash_gemm_i8_region {
    size_t input;
    size_t weight;
    size_t output;
};

template <typename T>
static bool rknpu_flash_matmul_pair(rknpu_i32_math & math, int rows, int width, int columns,
        const T * a0, const T * b0, int32_t * output0,
        const T * a1, const T * b1, int32_t * output1, bool reuse_weights = false, const rknpu_buffer_object * resident = nullptr) {
    rknpu_matmul_tile tile;
    constexpr auto type = sizeof(T) == 1 ? RKNPU_TYPE_I8 : RKNPU_TYPE_I16;
    if (rknpu_plan_cube_matmul(rows, width, columns, type, RKNPU_TYPE_I32, tile) < 0 ||
            tile.m != rows || tile.k != width || tile.n != columns ||
            !rknpu_chain_enabled()) {
        if constexpr (sizeof(T) == 1) {
            return !resident && rknpu_flash_matmul_i8(math, rows, width, columns, a0, b0, output0) &&
                   rknpu_flash_matmul_i8(math, rows, width, columns, a1, b1, output1);
        }
        return false;
    }
    auto & gemm = sizeof(T) == 1 ? math.gemm : math.prefill_pv;
    const int fd = math.fd;
    std::array<uint64_t, 256> regs0, regs1;
    constexpr size_t alignment = 64;
    const size_t input_bytes = GGML_PAD(size_t(rows) * width * sizeof(T), alignment);
    const size_t weight_bytes = size_t(columns) * width * sizeof(T);
    const size_t output_bytes = size_t(rows) * columns * sizeof(int32_t);
    const size_t input0 = sizeof(T) == 1 || resident ? 0 : 2 * weight_bytes;
    const size_t input1 = input0 + input_bytes + (sizeof(T) == 1 && !resident ? weight_bytes : 0);
    const size_t weight0 = sizeof(T) == 1 ? input_bytes : 0;
    const size_t weight1 = sizeof(T) == 1 ? input1 + input_bytes : weight_bytes;
    const size_t upload_end = input1 + input_bytes + (sizeof(T) == 1 && !resident ? weight_bytes : 0);
    const size_t output_offset = GGML_PAD(upload_end, alignment) + RKNPU_DMA_PADDING;
    const rknpu_flash_gemm_i8_region region0{input0, weight0, output_offset};
    const size_t output_gap = sizeof(T) == 1 ? RKNPU_DMA_PADDING : 0;
    const rknpu_flash_gemm_i8_region region1{input1, weight1, output_offset + output_bytes + output_gap};
    const rknpu_buffer_range download{region0.output, 2 * output_bytes + output_gap};
    const auto allocated = rknpu_buffer_ensure(fd, &gemm, region1.output + output_bytes + RKNPU_DMA_PADDING);
    if (allocated < 0) return false;
    const bool upload_weights = !resident && (!reuse_weights || allocated > 0);
    const size_t first_upload = upload_weights ? 0 : input0;
    const rknpu_buffer_range upload{first_upload, upload_end - first_upload};
    if (rknpu_buffer_begin_cpu_ranges(fd, &gemm, &upload, 1, 0)) return false;

    auto * storage = static_cast<int8_t *>(gemm.ptr);
    if constexpr (sizeof(T) == 1) {
        rknpu_flash_pack_input(storage + region0.input, a0, rows, width);
        rknpu_flash_pack_input(storage + region1.input, a1, rows, width);
        if (!resident) {
            rknpu_flash_pack_i8_weights(storage + region0.weight, b0, width, columns);
            rknpu_flash_pack_i8_weights(storage + region1.weight, b1, width, columns);
        }
    } else {
        const size_t bytes = size_t(rows) * width * sizeof(T);
        std::memcpy(storage + region0.input, a0, bytes);
        std::memcpy(storage + region1.input, a1, bytes);
        if (upload_weights) {
            std::memcpy(storage + region0.weight, b0, weight_bytes);
            std::memcpy(storage + region1.weight, b1, weight_bytes);
        }
    }
    if (rknpu_buffer_end_cpu_ranges(fd, &gemm, &upload, 1)) return false;

    rknpu_matmul_program params0{}, params1{};
    params0.m = params1.m = rows;
    params0.k = params1.k = width;
    params0.n = params1.n = columns;
    params0.input = { gemm.dma_address + region0.input, type, RKNPU_LAYOUT_CUBE, 0 };
    params0.weights = { resident ? resident->dma_address : gemm.dma_address + region0.weight, type, RKNPU_LAYOUT_PACKED_WEIGHTS, 0 };
    params0.output = { gemm.dma_address + region0.output, RKNPU_TYPE_I32, RKNPU_LAYOUT_CUBE, 0 };
    params0.commands = { regs0.data(), regs0.size(), 0 };
    params1.input = { gemm.dma_address + region1.input, type, RKNPU_LAYOUT_CUBE, 0 };
    params1.weights = { resident ? resident->dma_address + weight_bytes : gemm.dma_address + region1.weight, type, RKNPU_LAYOUT_PACKED_WEIGHTS, 0 };
    params1.output = { gemm.dma_address + region1.output, RKNPU_TYPE_I32, RKNPU_LAYOUT_CUBE, 0 };
    params1.commands = { regs1.data(), regs1.size(), 0 };
    if (rknpu_encode_matmul(&params0) || rknpu_encode_matmul(&params1) ||
            params0.commands.word_count != params1.commands.word_count) {
        if constexpr (sizeof(T) == 1) {
            return !resident && rknpu_flash_matmul_i8(math, rows, width, columns, a0, b0, output0) &&
                   rknpu_flash_matmul_i8(math, rows, width, columns, a1, b1, output1);
        }
        return false;
    }

    const size_t stride = rknpu_chain_words(params0.commands.word_count);
    if (rknpu_buffer_ensure(fd, &math.commands, 2 * stride * sizeof(uint64_t)) < 0 ||
            rknpu_buffer_begin_cpu(fd, &math.commands, 1, 0)) {
        return false;
    }
    std::array<rknpu_task, 2> tasks;
    if (rknpu_chain_pack(1, &math.commands, &tasks[0], 0, false, regs0.data(), params0.commands.word_count, 0) ||
            rknpu_chain_pack(1, &math.commands, &tasks[1], 1, true, regs1.data(), params1.commands.word_count, 0)) {
        rknpu_buffer_end_cpu(fd, &math.commands);
        return false;
    }

    const bool valid = rknpu_chain_verify(&math.commands, tasks.data(), 2) == 0;
    if (rknpu_buffer_end_cpu(fd, &math.commands) || !valid) {
        return false;
    }
    if (rknpu_submit_tasks(fd, tasks.data(), 2, resident ? &resident->handle : nullptr,
                resident ? 1 : 0, &gemm.handle, 1, RKNPU_SUBMIT_CHAINED) ||
            rknpu_buffer_begin_cpu_ranges(fd, &gemm, &download, 1, 2000000000LL)) {
        return false;
    }
    rknpu_flash_unpack_i8_output(reinterpret_cast<const int32_t *>(storage + region0.output),
            rows, columns, output0);
    rknpu_flash_unpack_i8_output(reinterpret_cast<const int32_t *>(storage + region1.output),
            rows, columns, output1);
    return rknpu_buffer_end_cpu_ranges(fd, &gemm, &download, 1) == 0;
}

int rknpu_submit_attention_chain(int fd, const rknpu_task * tasks);

template <typename Read>
static bool rknpu_flash_matmul_resident_output(rknpu_i32_math & math, int width, int columns, const int8_t * input,
        rknpu_i32_math::kv_codes & cache, bool packed_input, const Read & read, size_t next_input_bytes = 0) {
    constexpr int rows = group_heads;
    constexpr int programs = 4;
    constexpr int program_words = 256;
    const int outer = GGML_PAD(columns * 2 / 3, 32);
    if (!rknpu_submit_parallel_supported() || outer >= columns || !rknpu_chain_enabled()) return false;
    const auto gemm_input_bytes = size_t(kv_heads) * rows * width;
    const auto output_offset = std::max(gemm_input_bytes, next_input_bytes) + RKNPU_DMA_PADDING;
    const auto output_size = size_t(rows) * columns * sizeof(int32_t);
    const auto group_stride = output_size + RKNPU_DMA_PADDING;
    const rknpu_buffer_range upload{0, gemm_input_bytes};
    const rknpu_buffer_range download{output_offset, group_stride + output_size};
    auto & gemm = math.gemm;
    auto & program = cache.decode_program;
    const auto & weights = cache.decode_weights;
    const int fd = math.fd;
    const size_t required = download.offset + download.size + RKNPU_DMA_PADDING;
    if ((!input && gemm.size < required) || rknpu_buffer_ensure(fd, &gemm, required) < 0 ||
            rknpu_buffer_ensure(fd, &program, programs * program_words * sizeof(uint64_t)) < 0) return false;
    auto * storage = static_cast<int8_t *>(gemm.ptr);
    if (input) {
        // Each input cache line is overwritten after the previous synchronous submit.
        if (packed_input) {
            std::memcpy(storage, input, gemm_input_bytes);
        } else {
            for (int g = 0; g < kv_heads; ++g) {
                rknpu_flash_pack_input(storage + g * rows * width, input + g * rows * width, rows, width);
            }
        }
        if (rknpu_buffer_end_cpu_ranges(fd, &gemm, &upload, 1)) return false;
    }
    if (cache.decode_gemm_address != gemm.dma_address || cache.decode_weight_address != weights.dma_address ||
            cache.decode_program_width != width + columns || cache.decode_output_offset != output_offset) {
        cache.decode_program_width = 0;
        if (rknpu_buffer_begin_cpu(fd, &program, 1, 0)) return false;
        std::array<std::array<uint64_t, program_words>, programs> commands;
        std::array<uint32_t, programs> counts;
        for (int i = 0; i < programs; ++i) {
            const int group = i / 2;
            const int first = i == 1 ? outer : i == 3 ? columns - outer : 0;
            const int count = (i == 0 || i == 3) ? outer : columns - outer;
            rknpu_matmul_program params{};
            params.m = rows;
            params.k = width;
            params.n = count;
            params.input = {gemm.dma_address + group * rows * width, RKNPU_TYPE_I8, RKNPU_LAYOUT_CUBE, 0};
            params.weights = {weights.dma_address + size_t(group * columns + first) * width,
                    RKNPU_TYPE_I8, RKNPU_LAYOUT_PACKED_WEIGHTS, 0};
            params.output = {gemm.dma_address + output_offset + group * group_stride + size_t(first) * rows * sizeof(int32_t),
                    RKNPU_TYPE_I32, RKNPU_LAYOUT_CUBE, 0};
            params.commands = {commands[i].data(), program_words, 0};
            if (rknpu_encode_matmul(&params)) {
                rknpu_buffer_end_cpu(fd, &program);
                return false;
            }
            counts[i] = params.commands.word_count;
        }
        bool valid = true;
        for (int i = 0; i < programs; ++i) {
            const int next = i == 1 ? 2 : i;
            valid = valid && rknpu_chain_pack_at(&program, &cache.decode_tasks[i], i * program_words, next * program_words,
                        commands[i].data(), counts[i], counts[next]) == 0;
        }
        valid = valid && rknpu_chain_verify(&program, cache.decode_tasks.data() + 1, 2) == 0;
        if (rknpu_buffer_end_cpu(fd, &program) || !valid) return false;
        cache.decode_gemm_address = gemm.dma_address;
        cache.decode_weight_address = weights.dma_address;
        cache.decode_program_width = width + columns;
        cache.decode_output_offset = output_offset;
    }
    if (rknpu_submit_attention_chain(fd, cache.decode_tasks.data()) ||
            rknpu_buffer_begin_cpu_ranges(fd, &gemm, &download, 1, 2000000000LL)) return false;
    return read(storage + output_offset, group_stride);
}

static bool rknpu_flash_matmul_resident(rknpu_i32_math & math, int width, int columns, const int8_t * input,
        rknpu_i32_math::kv_codes & cache, int32_t * output, bool packed_input = false) {
    return rknpu_flash_matmul_resident_output(math, width, columns, input, cache, packed_input,
            [&](const int8_t * data, size_t stride) {
        for (int g = 0; g < kv_heads; ++g) {
            const auto * from = reinterpret_cast<const int32_t *>(data + g * stride);
            rknpu_flash_unpack_i8_output(from, group_heads, columns, output + g * group_heads * columns);
        }
        return true;
    });
}

template <size_t Heads>
static bool rknpu_flash_normalize_i8(rknpu_i32_math & math, std::array<int32_t, Heads * head_width> & values,
        const std::array<int32_t, Heads> & denominators, unsigned fractional_bits, int rows = Heads, bool cached = false) {
    using op = rknpu_i32_op;
    enum { zero, divisor, seed, two, limit, numerator, mantissa, inverse, product, correction, scaled, clamped };
    constexpr int mantissa_one = 1 << 14;
    constexpr int inverse_one = 1 << 15;
    // Pad each scalar to the DPU's 16-byte row alignment.
    constexpr int stride = 4;
    const int count = rows * stride;
    const int output_count = rows * head_width;
    const bool chained = rknpu_chain_enabled();
    std::array<int32_t, Heads * stride> lanes{};
    std::array<rknpu_i32_scale, Heads> mantissa_scales, output_scales;
    for (int head = 0; head < rows; ++head) {
        const int32_t denominator = denominators[head];
        if (denominator <= 0) return false;
        const unsigned bits = 32 - __builtin_clz(static_cast<unsigned>(denominator));
        lanes[head * stride] = denominator;
        mantissa_scales[head] = {bits < 14 ? 1u << (14 - bits) : 1, bits > 14 ? bits - 14 : 0};
        output_scales[head].shift = 14 + bits - fractional_bits;
    }
    using step = rknpu_i32_math::step;
    // Newton refinement of x <- x * (2 - 2 * d * x).
    const std::array refine = {
        step{product, mantissa, inverse, op::multiply, 1, 13},
        step{correction, two, product, op::subtract},
        step{seed, correction, inverse, op::multiply, 1, 15},
        step{inverse, seed, limit, op::minimum},
    };
    // Seed half the reciprocal with 24/17 - (16/17) * d for d in [0.5, 1].
    const std::array reciprocal = {
        step{product, mantissa, zero, op::add, (32 * mantissa_one + 8) / 17, 14},
        step{inverse, seed, product, op::subtract},
        refine[0], refine[1], refine[2], refine[3],
        refine[0], refine[1], refine[2], refine[3],
    };
    const int32_t upper = 127 * int32_t(1u << fractional_bits);
    const int32_t lower = -128 * int32_t(1u << fractional_bits);
    if (chained && cached) {
        constexpr int first_mantissa = mantissa_one / 2;
        constexpr int table_size = mantissa_one - first_mantissa + 4;
        auto & reciprocals = math.decode_reciprocals;
        if (reciprocals.empty()) {
            std::vector<int32_t> mantissas(table_size);
            for (int i = 0; i < table_size; ++i) mantissas[i] = first_mantissa + i;
            auto commands = reciprocal;
            size_t length = 0;
            for (size_t i = 0; i < reciprocal.size(); ++i) {
                auto command = reciprocal[i];
                if (command.kind == op::multiply && command.out == seed) {
                    command.out = inverse;
                    command.relux_limit = (inverse_one - 1) << command.shift;
                    ++i;
                }
                commands[length++] = command;
            }
            math.set_layout(table_size);
            if (!math.upload({{zero, table_size}, {mantissa, table_size, mantissas.data()},
                              {seed, table_size, nullptr, (24 * inverse_one + 8) / 17},
                              {two, table_size, nullptr, 2 * inverse_one}}) ||
                    !math.run_chain(table_size, commands, length) ||
                    !math.read(inverse, mantissas.data(), table_size)) return false;
            reciprocals = std::move(mantissas);
        }
        const auto shift = std::max_element(output_scales.begin(), output_scales.begin() + rows,
                [](const rknpu_i32_scale & a, const rknpu_i32_scale & b) { return a.shift < b.shift; })->shift;
        std::array<int32_t, Heads * head_width> factors, raised;
        bool valid = shift <= 26;
        for (int head = 0; valid && head < rows; ++head) {
            const auto m = mantissa_scales[head];
            const unsigned d = denominators[head];
            const unsigned floor = (d * m.multiplier) >> m.shift;
            const unsigned bits = m.shift ? (d + (1u << (m.shift - 1)) - ((floor & 1u) == 0)) >> m.shift : floor;
            if (bits < first_mantissa || bits >= first_mantissa + table_size) {
                valid = false;
                break;
            }
            const int32_t factor = reciprocals[bits - first_mantissa];
            if (factor < 0 || factor >= inverse_one) {
                valid = false;
                break;
            }
            const int32_t left = shift - output_scales[head].shift;
            const int offset = head * head_width;
            const auto exp = vdupq_n_s32(left);
            const auto coeff = vdupq_n_s32(factor);
            // INT8 PV bounds the numerator by 128 times the denominator.
            for (int c = offset; c < offset + head_width; c += 4) {
                vst1q_s32(raised.data() + c, vshlq_s32(vld1q_s32(values.data() + c), exp));
                vst1q_s32(factors.data() + c, coeff);
            }
        }
        if (valid) {
            const step multiply{scaled, numerator, mantissa, op::multiply_shift, 1, shift};
            step clip{clamped, scaled, two, op::add};
            clip.cvt_offset = lower;
            clip.relux_limit = upper - lower;
            math.set_layout(output_count);
            if (math.upload({{two, output_count, nullptr, -lower}, {numerator, output_count, raised.data()},
                             {mantissa, output_count, factors.data()}}, true) &&
                    math.run_chain(output_count, std::array{multiply, clip}, 2) &&
                    math.read(clamped, values.data(), output_count)) return true;
        }
    }
    if (chained) {
        std::array<int, Heads> heads;
        for (int head = 0; head < rows; ++head) heads[head] = head;
        std::sort(heads.begin(), heads.begin() + rows, [&](int a, int b) {
            return output_scales[a].shift < output_scales[b].shift;
        });
        std::array<int32_t, Heads * head_width> inputs;
        std::array<int32_t, Heads * stride> ordered;
        std::array<int32_t, Heads * (stride + head_width)> maxima, minima;
        std::fill_n(maxima.data(), count, 2 * inverse_one);
        std::fill_n(minima.data(), count, inverse_one - 1);
        constexpr bool fused_clip = true;
        std::fill_n(maxima.data() + count, output_count, fused_clip ? -lower : upper);
        if constexpr (!fused_clip) std::fill_n(minima.data() + count, output_count, lower);
        constexpr unsigned width = head_width / stride;
        constexpr size_t broadcast_steps = 6;
        std::array<step, 2 * Heads + reciprocal.size() + broadcast_steps + 2> sequence;
        std::array<step, Heads> normalize;
        size_t length = 0, norm_count = 0;
        for (int first = 0; first < rows;) {
            const unsigned shift = output_scales[heads[first]].shift;
            const auto scale = mantissa_scales[heads[first]];
            int end = first;
            do {
                const int head = heads[end];
                std::fill_n(ordered.data() + end * stride, stride, denominators[head]);
                std::copy_n(values.data() + head * head_width, head_width, inputs.data() + end * head_width);
                ++end;
            } while (end < rows && output_scales[heads[end]].shift == shift);
            const int row = first * stride, offset = first * head_width;
            sequence[length++] = {mantissa, divisor, zero, op::add, scale.multiplier, scale.shift,
                    (end - first) * stride, row, row, row};
            normalize[norm_count++] = {scaled, numerator, mantissa, op::multiply_shift, 1, shift,
                    (end - first) * head_width, offset, offset, offset};
            first = end;
        }
        for (size_t i = 0; i < reciprocal.size(); ++i) {
            auto command = reciprocal[i];
            command.elements = count;
            if (command.kind == op::multiply && command.out == seed) {
                // Clip the wide product before its rounded shift.
                command.out = inverse;
                command.relux_limit = (inverse_one - 1) << command.shift;
                ++i;
            }
            sequence[length++] = command;
        }
        // Scatter one reciprocal atom to the start of each head, then double the covered width.
        sequence[length++] = {mantissa, inverse, zero, op::add, 1, 0, count, 0, 0, 0, unsigned(rows), 0, 0, width - 1};
        for (unsigned copied = 1; copied < width; copied *= 2) {
            const unsigned gap = width - copied;
            sequence[length++] = {mantissa, mantissa, zero, op::add, 1, 0, int(copied * count), 0, 0,
                    int(copied * stride), unsigned(rows), gap, gap, gap};
        }
        std::copy_n(normalize.data(), norm_count, sequence.data() + length);
        length += norm_count;
        if constexpr (fused_clip) {
            // Shift the lower bound to zero for RELUX, then restore it in the output converter.
            step clip{clamped, scaled, two, op::add, 1, 0, output_count, count};
            clip.cvt_offset = lower;
            clip.relux_limit = upper - lower;
            sequence[length++] = clip;
        } else {
            sequence[length++] = {clamped, scaled, limit, op::maximum, 1, 0, output_count, count};
            sequence[length++] = {scaled, clamped, two, op::minimum, 1, 0, output_count, count};
        }
        math.set_layout(output_count + count);
        if (!math.upload({{zero, output_count}, {divisor, count, ordered.data()},
                          {seed, count, nullptr, (24 * inverse_one + 8) / 17},
                          {two, count + output_count, maxima.data()}, {limit, count + (fused_clip ? 0 : output_count), minima.data()},
                          {numerator, output_count, inputs.data()}}) ||
                !math.run_chain(output_count, sequence, length) ||
                !math.read(fused_clip ? clamped : scaled, inputs.data(), output_count)) return false;
        for (int i = 0; i < rows; ++i) {
            std::copy_n(inputs.data() + i * head_width, head_width, values.data() + heads[i] * head_width);
        }
        return true;
    }
    math.set_layout(output_count);
    if (!math.upload({{zero, output_count}, {divisor, count, lanes.data()},
                      {seed, count, nullptr, (24 * inverse_one + 8) / 17}, {two, count, nullptr, 2 * inverse_one},
                      {limit, count, nullptr, inverse_one - 1}}) ||
            !math.run_scaled_rows(mantissa, divisor, zero, stride, op::add, mantissa_scales) ||
            !math.run_sequence(count, reciprocal) || !math.read(inverse, lanes.data(), count)) return false;
    for (int head = 0; head < rows; ++head) {
        output_scales[head].multiplier = lanes[head * stride];
    }
    const std::array clip = { step{clamped, scaled, limit, op::maximum}, step{scaled, clamped, two, op::minimum} };
    if (!math.upload({{two, output_count, nullptr, upper}, {limit, output_count, nullptr, lower},
                      {numerator, output_count, values.data()}})) return false;
    return math.run_scaled_rows(scaled, numerator, zero, head_width, op::add, output_scales) &&
           math.run_sequence(values.size(), clip) &&
           math.read(scaled, values.data(), output_count);
}

bool rknpu_supports_flash_attn_i8(const ggml_tensor * node) {
    const auto * q = node->src[0];
    const auto * k = node->src[1];
    const auto * v = node->src[2];
    const auto * mask = node->src[3];
    const float scale = ggml_get_op_params_f32(node, 0);
    const bool paired_decode = q && k && v && q->ne[1] == 1 && k->ne[2] == 4 &&
            k->ne[1] >= 1024 && k->ne[1] <= decode_slots &&
            q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 &&
            k->nb[1] == 4 * head_width * sizeof(ggml_fp16_t) && k->nb[2] == head_width * sizeof(ggml_fp16_t) &&
            v->nb[1] == k->nb[1] && v->nb[2] == k->nb[2] && !node->src[6] && !node->src[7] &&
            rknpu_chain_enabled() && rknpu_submit_parallel_supported();
    return q && k && v && mask && !node->src[4] && !node->src[5] &&
           ((q->type == GGML_TYPE_I8 && k->type == GGML_TYPE_I8 && v->type == GGML_TYPE_I8) ||
            (q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16)) &&
           q->ne[0] == head_width && q->ne[1] > 0 && q->ne[1] <= 512 &&
           q->ne[2] == query_heads && q->ne[3] == 1 && k->ne[0] == head_width &&
           k->ne[1] > 0 && k->ne[1] <= 131072 && (k->ne[2] == kv_heads || paired_decode) && k->ne[3] == 1 &&
           ggml_are_same_shape(k, v) && ggml_is_contiguous_rows(q) && ggml_is_contiguous_rows(k) &&
           ggml_is_contiguous_rows(v) && mask->type == GGML_TYPE_F16 && ggml_is_contiguous(mask) &&
           mask->ne[0] == k->ne[1] && mask->ne[1] >= q->ne[1] && mask->ne[2] == 1 && mask->ne[3] == 1 &&
           node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) && node->ne[0] == head_width &&
           node->ne[1] == query_heads && node->ne[2] == q->ne[1] && node->ne[3] == 1 &&
           scale > 0 && std::isfinite(scale) && ggml_get_op_params_f32(node, 1) == 0 && ggml_get_op_params_f32(node, 2) == 0;
}

static float32x4_t rknpu_flash_load_f32(const float * input) {
    return vld1q_f32(input);
}

static float32x4_t rknpu_flash_load_f32(const ggml_fp16_t * input) {
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(input)));
}

template <typename T>
static void rknpu_flash_quantize_row(const T * input, int8_t * output, float32x4_t divisor) {
    for (int d = 0; d < head_width; d += 8) {
        const int32x4_t low = vcvtaq_s32_f32(vdivq_f32(rknpu_flash_load_f32(input + d), divisor));
        const int32x4_t high = vcvtaq_s32_f32(vdivq_f32(rknpu_flash_load_f32(input + d + 4), divisor));
        vst1_s8(output + d, vmovn_s16(vcombine_s16(vmovn_s32(low), vmovn_s32(high))));
    }
}

template <typename T>
static bool rknpu_flash_quantize(const ggml_tensor * tensor, int head, int first, int rows, int8_t * output, float & scale) {
    const auto row = [&](int i) {
        return reinterpret_cast<const T *>(static_cast<const char *>(tensor->data) + head * tensor->nb[2] + (first + i) * tensor->nb[1]);
    };
    float32x4_t maxima = vdupq_n_f32(0);
    for (int i = 0; i < rows; ++i) {
        const auto * input = row(i);
        for (int d = 0; d < head_width; d += 4) {
            maxima = vmaxq_f32(maxima, vabsq_f32(rknpu_flash_load_f32(input + d)));
        }
    }
    const float peak = vmaxvq_f32(maxima);
    if (!std::isfinite(peak)) return false;
    scale = peak > 0 ? std::max(peak / 127, std::numeric_limits<float>::min()) : 1;
    const float32x4_t divisor = vdupq_n_f32(scale);
    for (int i = 0; i < rows; ++i) {
        rknpu_flash_quantize_row(row(i), output + i * head_width, divisor);
    }
    return true;
}

static void rknpu_flash_pack_value_rows(int16_t * dest, const int8_t * source, int keys, int first, int end) {
    constexpr int channel_tile = 16, key_tile = 32;
    for (int d = 0; d < head_width; d += channel_tile) {
        for (int k = first; k < end; ++k) {
            auto * tile = dest + d * keys + (k / key_tile) * channel_tile * key_tile + k % key_tile;
            const auto * row = source + k * head_width + d;
            for (int c = 0; c < channel_tile; ++c) tile[c * key_tile] = row[c];
        }
    }
}

static void rknpu_flash_pack_value_sum(int16_t * dest, int keys, int columns) {
    std::fill_n(dest + head_width * keys, (columns - head_width) * keys, 0);
    for (int k = 0; k < keys; k += 32) {
        std::fill_n(dest + rknpu_weight_offset_i16(keys, head_width + 1, k + 1), 32, 1);
    }
}

static bool rknpu_flash_quantize_cache(const ggml_fp16_t * source, int stride, int rows, int8_t * output, float & scale) {
    uint16x8_t maxima = vdupq_n_u16(0);
    uint16x8_t maxima1 = maxima, maxima2 = maxima, maxima3 = maxima;
    const auto sign = vdupq_n_u16(0x7fff);
    for (int row = 0; row < rows; ++row) {
        const auto * input = source + row * stride;
        for (int d = 0; d < head_width; d += 32) {
            maxima = vmaxq_u16(maxima, vandq_u16(vld1q_u16(input + d), sign));
            maxima1 = vmaxq_u16(maxima1, vandq_u16(vld1q_u16(input + d + 8), sign));
            maxima2 = vmaxq_u16(maxima2, vandq_u16(vld1q_u16(input + d + 16), sign));
            maxima3 = vmaxq_u16(maxima3, vandq_u16(vld1q_u16(input + d + 24), sign));
        }
    }
    const uint16_t bits = vmaxvq_u16(vmaxq_u16(vmaxq_u16(maxima, maxima1), vmaxq_u16(maxima2, maxima3)));
    if (bits >= 0x7c00) return false;
    const float peak = ggml_fp16_to_fp32(bits);
    scale = peak > 0 ? peak / 127 : 1;
    const auto divisor = vdupq_n_f32(scale);
    for (int row = 0; row < rows; ++row) {
        rknpu_flash_quantize_row(source + row * stride, output + row * head_width, divisor);
    }
    return true;
}

static uint16_t rknpu_flash_half_peak(const ggml_fp16_t * source, int stride, int begin, int end) {
    auto peak = vdupq_n_u16(0);
    const auto sign = vdupq_n_u16(0x7fff);
    for (int row = begin; row < end; ++row) {
        const auto * input = source + row * stride;
        for (int d = 0; d < head_width; d += 8) {
            peak = vmaxq_u16(peak, vandq_u16(vld1q_u16(input + d), sign));
        }
    }
    return vmaxvq_u16(peak);
}

static bool rknpu_flash_update_kv(const ggml_tensor * tensor, rknpu_i32_math::kv_codes & cache,
        int live, int padded, int value_columns = 0, bool defer_snapshot = false) {
    constexpr int stride = kv_heads * head_width;
    const auto * source = static_cast<const ggml_fp16_t *>(tensor->data);
    const int source_stride = tensor->nb[1] / sizeof(*source);
    const size_t elements = size_t(live) * stride;
    const int saved = cache.source.size() / stride;
    const int common = std::min(saved, live);
    int previous = common;
    if (!defer_snapshot && source_stride != stride) {
        previous = 0;
        while (previous < common && std::memcmp(source + size_t(previous) * source_stride,
                cache.source.data() + size_t(previous) * stride, stride * sizeof(*source)) == 0) {
            ++previous;
        }
    } else if (!defer_snapshot && common && std::memcmp(source, cache.source.data(), size_t(common) * stride * sizeof(*source)) != 0) {
        previous = 0;
        int end = common;
        while (previous + 1 < end) {
            const int middle = previous + (end - previous) / 2;
            const size_t offset = size_t(previous) * stride;
            const size_t bytes = size_t(middle - previous) * stride * sizeof(*source);
            if (std::memcmp(source + offset, cache.source.data() + offset, bytes) == 0) {
                previous = middle;
            } else {
                end = middle;
            }
        }
    }
    for (int group = 0; group < kv_heads; ++group) {
        auto & codes = cache.codes[group];
        codes.resize(size_t(padded) * head_width);
        int first = 0;
        if (previous) {
            const auto bits = rknpu_flash_half_peak(source + group * head_width, source_stride, previous, live);
            if (bits >= 0x7c00) {
                if (!defer_snapshot) cache.source.clear();
                return false;
            }
            const float appended = ggml_fp16_to_fp32(bits) / 127;
            // Scale 1 is also used for an all-zero prefix.
            const bool fits = appended == 0 || (cache.scales[group] != 1 && appended <= cache.scales[group]);
            if (fits && (previous == saved || ggml_fp16_to_fp32(rknpu_flash_half_peak(
                    cache.source.data() + group * head_width, stride, previous, saved)) / 127 < cache.scales[group])) {
                first = previous;
            }
        }
        if (first == 0) {
            if (!rknpu_flash_quantize_cache(source + group * head_width, source_stride, live, codes.data(), cache.scales[group])) {
                if (!defer_snapshot) cache.source.clear();
                return false;
            }
        } else {
            const auto divisor = vdupq_n_f32(cache.scales[group]);
            for (int row = first; row < live; ++row) {
                rknpu_flash_quantize_row(source + row * source_stride + group * head_width, codes.data() + row * head_width, divisor);
            }
        }
        std::fill(codes.begin() + live * head_width, codes.end(), 0);
        cache.updated_from[group] = first;
        if (value_columns) {
            auto & packed = cache.packed_values[group];
            const size_t count = size_t(padded) * value_columns;
            const bool same_width = packed.size() == count;
            cache.updated_from[group] = same_width ? first : 0;
            packed.resize(count);
            if (first && same_width) {
                rknpu_flash_pack_value_rows(packed.data(), codes.data(), padded, first, live);
            } else {
                rknpu_flash_pack_value_rows(packed.data(), codes.data(), padded, 0, padded);
                rknpu_flash_pack_value_sum(packed.data(), padded, value_columns);
            }
        }
    }
    if (!defer_snapshot) {
        cache.source.resize(elements);
        if (source_stride == stride) {
            std::copy(source + size_t(previous) * stride, source + elements, cache.source.data() + size_t(previous) * stride);
        } else {
            for (int row = previous; row < live; ++row) {
                std::copy_n(source + size_t(row) * source_stride, stride, cache.source.data() + size_t(row) * stride);
            }
        }
    }
    return true;
}

static bool rknpu_flash_i8_codes(const ggml_tensor * tensor, int head, int first, int rows, int8_t * output, float & scale) {
    switch (tensor->type) {
        case GGML_TYPE_F32: return rknpu_flash_quantize<float>(tensor, head, first, rows, output, scale);
        case GGML_TYPE_F16: return rknpu_flash_quantize<ggml_fp16_t>(tensor, head, first, rows, output, scale);
        case GGML_TYPE_I8:
            scale = 1;
            for (int i = 0; i < rows; ++i) {
                std::memcpy(output + i * head_width, static_cast<const char *>(tensor->data) +
                        head * tensor->nb[2] + (first + i) * tensor->nb[1], head_width);
            }
            return true;
        default: return false;
    }
}

template <size_t Heads>
static bool rknpu_flash_score_gains(const std::array<double, Heads> & scales,
        std::array<rknpu_i32_scale, Heads> & gains) {
    for (size_t head = 0; head < Heads; ++head) {
        const double gain = scales[head] * 128;
        if (gain >= std::ldexp(1.0, -25)) {
            if (!(gain <= 256)) return false;
            rknpu_quantize_scale(float(gain), &gains[head].multiplier, &gains[head].shift);
        }
    }
    return true;
}

template <int PrefixKeys>
static bool rknpu_flash_qk_pv_short(rknpu_i32_math & math, int32_t * partial,
        const uint16_t * mask, int keys, const std::array<double, query_heads> & scales, unsigned weight_max,
        const std::array<std::array<int8_t, group_heads * head_width>, kv_heads> & query_codes,
        const std::array<std::vector<int8_t>, kv_heads> & key_codes,
        const std::array<std::vector<int8_t>, kv_heads> & value_codes, int columns) {
    constexpr int prefix_keys = PrefixKeys;
    constexpr int packed_keys = prefix_keys * 4;
    constexpr int group_result = group_heads * packed_keys;
    constexpr size_t query_bytes = group_heads * head_width;
    constexpr size_t key_bytes = packed_keys * head_width;
    // The DPU writes four INT16 weights and four padding lanes in each atom.
    constexpr int pv_width = prefix_keys * 8;
    const size_t value_bytes = pv_width * columns * sizeof(int16_t);
    const size_t group_bytes = query_bytes + key_bytes + value_bytes;
    constexpr int32_t masked = std::numeric_limits<int32_t>::min() / 2;
    std::array<rknpu_i32_scale, query_heads> gains{};
    if (!rknpu_flash_score_gains(scales, gains)) return false;
    std::array<int32_t, prefix_keys> bias;
    bias.fill(masked);
    for (int i = 0; i < keys; ++i) {
        bias[i] = mask[i] == 0xfc00 ? masked : std::lround(ggml_fp16_to_fp32(mask[i]) * 128);
    }
    const int fd = math.fd;
    auto & gemm = math.gemm;
    const rknpu_buffer_range upload{0, kv_heads * group_bytes};
    const size_t result_bytes = group_heads * columns * sizeof(int32_t);
    const rknpu_buffer_range download{upload.size + RKNPU_DMA_PADDING, result_bytes * kv_heads};
    if (rknpu_buffer_ensure(fd, &gemm, download.offset + download.size + RKNPU_DMA_PADDING) < 0 ||
            rknpu_buffer_begin_cpu_ranges(fd, &gemm, &upload, 1, 0)) return false;
    auto * storage = static_cast<int8_t *>(gemm.ptr);
    math.set_layout(kv_heads * group_result);
    std::array<std::array<uint64_t, 256>, kv_heads> prefix;
    uint32_t words = 0, pv_words = 0;
    std::array<std::array<uint64_t, 256>, kv_heads> suffix;
    std::array<int, query_heads> head_order;
    std::array<rknpu_i32_scale, query_heads> sorted_gains;
    for (int group = 0; group < kv_heads; ++group) {
        auto * order = head_order.data() + group * group_heads;
        for (int head = 0; head < group_heads; ++head) order[head] = head;
        std::sort(order, order + group_heads, [&](int a, int b) {
            return gains[group * group_heads + a].shift < gains[group * group_heads + b].shift;
        });
        std::array<int8_t, group_heads * head_width> sorted_query;
        for (int head = 0; head < group_heads; ++head) {
            sorted_gains[group * group_heads + head] = gains[group * group_heads + order[head]];
            std::copy_n(query_codes[group].data() + order[head] * head_width, head_width,
                        sorted_query.data() + head * head_width);
        }
        auto * const data = storage + group * group_bytes;
        rknpu_flash_pack_input(data, sorted_query.data(), group_heads, head_width);
        auto * const weight = data + query_bytes;
        // Four copies put each QK score in one DPU atom for strided scaling.
        const std::array<int8_t, head_width> zero_key{};
        for (int j = 0; j < prefix_keys; ++j) {
            const auto * key = bias[j] == masked ? zero_key.data() : key_codes[group].data() + j * head_width;
            for (int lane = 0; lane < 4; ++lane) {
                for (int c = 0; c < head_width; c += 32) {
                    std::memcpy(weight + rknpu_weight_offset_i8(head_width, j * 4 + lane + 1, c + 1), key + c, 32);
                }
            }
        }
        rknpu_matmul_program params{};
        params.m = group_heads;
        params.k = head_width;
        params.n = packed_keys;
        params.input = { gemm.dma_address + group * group_bytes, RKNPU_TYPE_I8, RKNPU_LAYOUT_CUBE, 0 };
        params.weights = { params.input.iova + query_bytes, RKNPU_TYPE_I8, RKNPU_LAYOUT_PACKED_WEIGHTS, 0 };
        params.output = { math.data.dma_address + group * group_result * sizeof(int32_t), RKNPU_TYPE_I32, RKNPU_LAYOUT_CUBE, 0 };
        params.commands = { prefix[group].data(), prefix[group].size(), 0 };
        if (rknpu_encode_matmul(&params) ||
                (words && words != params.commands.word_count)) return false;
        words = params.commands.word_count;

        auto * pv_weights = reinterpret_cast<int16_t *>(data + query_bytes + key_bytes);
        std::fill_n(pv_weights, size_t(pv_width) * columns, 0);
        for (int col = 0; col < columns; ++col) {
            for (int j = 0; j < keys; j += 4) {
                auto * atom = pv_weights + rknpu_weight_offset_i16(pv_width, col + 1, j * 8 + 1);
                const auto * source = value_codes[group].data() + col * GGML_PAD(keys, 32) + j;
                for (int lane = 0; lane < std::min(4, keys - j); ++lane) atom[lane * 8] = source[lane];
            }
        }
        params.k = pv_width;
        params.n = columns;
        params.input.iova = math.data.dma_address +
                (rknpu_i32_math::pv_input_buffer * kv_heads + group) * group_result * sizeof(int32_t);
        params.weights.iova += key_bytes;
        params.output = { gemm.dma_address + download.offset + group * result_bytes, RKNPU_TYPE_I32, RKNPU_LAYOUT_CUBE, 0 };
        params.commands = { suffix[group].data(), suffix[group].size(), 0 };
        params.input.type = params.weights.type = RKNPU_TYPE_I16;
        if (rknpu_encode_matmul(&params) ||
                (pv_words && pv_words != params.commands.word_count)) return false;
        pv_words = params.commands.word_count;
    }
    if (rknpu_buffer_end_cpu_ranges(fd, &gemm, &upload, 1) ||
            !math.qk_pv_short<PrefixKeys>(keys, bias.data(), sorted_gains, masked, weight_max, prefix, words, suffix, pv_words) ||
            rknpu_buffer_begin_cpu_ranges(fd, &gemm, &download, 1, 2000000000LL)) return false;
    for (int group = 0; group < kv_heads; ++group) {
        auto * output = reinterpret_cast<const int32_t *>(storage + download.offset + group * result_bytes);
        for (int column = 0; column < columns; column += 4) {
            for (int head = 0; head < group_heads; ++head) {
                const int original = head_order[group * group_heads + head];
                std::copy_n(output + column * group_heads + head * 4, 4,
                    partial + (group * group_heads + original) * columns + column);
            }
        }
    }
    return rknpu_buffer_end_cpu_ranges(fd, &gemm, &download, 1) == 0;
}

template <size_t Heads>
static bool rknpu_flash_weights(rknpu_i32_math & math, std::vector<int32_t> & scores,
        const uint16_t * mask, int keys, const std::array<double, Heads> & scales,
        unsigned weight_max) {
    using op = rknpu_i32_op;
    constexpr int block_keys = rknpu_i32_math::block_size / Heads;
    std::array<rknpu_i32_scale, Heads> gains{};
    if (!rknpu_flash_score_gains(scales, gains)) return false;
    std::array<int32_t, rknpu_i32_math::block_size> packed, bias;
    for (int offset = 0; offset < keys; offset += block_keys) {
        const int count = std::min(block_keys, keys - offset);
        const int stride = math.padded(count);
        const int packed_count = Heads * stride;
        math.set_layout(packed_count);
        bool has_bias = false;
        for (int i = 0; i < count; ++i) {
            const uint16_t value = mask[offset + i];
            const int32_t mask_bias = value != 0xfc00 ? std::lround(ggml_fp16_to_fp32(value) * 128) : 0;
            has_bias |= mask_bias != 0;
            for (size_t head = 0; head < Heads; ++head) {
                packed[head * stride + i] = scores[(offset + i) * Heads + head];
                bias[head * stride + i] = mask_bias;
            }
        }
        for (size_t head = 0; head < Heads; ++head) {
            std::fill_n(packed.data() + head * stride + count, stride - count, 0);
            std::fill_n(bias.data() + head * stride + count, stride - count, 0);
        }
        const bool uploaded = has_bias ?
                math.upload({{0, packed_count, packed.data()}, {1, packed_count}, {2, packed_count, bias.data()}}) :
                math.upload({{0, packed_count, packed.data()}, {1, packed_count}});
        if (!uploaded || !math.run_scaled_rows(3, 0, 1, count, op::add, gains) ||
                (has_bias && !math.run(4, 3, 2, packed_count, op::add)) ||
                !math.read(has_bias ? 4 : 3, packed.data(), packed_count)) return false;
        for (int i = 0; i < count; ++i) {
            auto * row = scores.data() + (offset + i) * Heads;
            for (size_t head = 0; head < Heads; ++head) {
                row[head] = mask[offset + i] == 0xfc00 ? std::numeric_limits<int32_t>::min() / 2 : packed[head * stride + i];
            }
        }
    }
    if (keys > 1 && keys <= rknpu_i32_math::short_exponent_columns && rknpu_chain_enabled()) {
        if (!math.exponentiate_short_rows<Heads>(scores, keys, std::numeric_limits<int32_t>::min() / 2,
                weight_max)) return false;
    } else {
        std::array<int32_t, Heads> maxima;
        if (!math.reduce_rows(scores, keys, op::maximum, std::numeric_limits<int32_t>::min(), maxima) ||
                !math.exponentiate_rows(scores, keys, maxima, weight_max)) return false;
    }
    for (int i = 0; i < keys; ++i) {
        if (mask[i] == 0xfc00) std::fill_n(scores.data() + i * Heads, Heads, 0);
    }
    std::fill(scores.begin() + keys * Heads, scores.end(), 0);
    return true;
}

static bool rknpu_flash_quantize_query(const ggml_tensor * query, int token, double attention_scale,
        const std::array<float, kv_heads> & key_scales, const std::array<int8_t *, kv_heads> & codes,
        std::array<double, query_heads> & score_scales) {
    for (int group = 0; group < kv_heads; ++group) {
        for (int head = 0; head < group_heads; ++head) {
            const int query_head = group * group_heads + head;
            float query_scale;
            if (!rknpu_flash_i8_codes(query, query_head, token, 1, codes[group] + head * head_width, query_scale)) return false;
            score_scales[query_head] = attention_scale * query_scale * key_scales[group];
        }
    }
    return true;
}

static bool rknpu_flash_write_output(rknpu_i32_math & math, float * output,
        std::array<int32_t, query_heads * head_width> & values, const std::array<int32_t, query_heads> & denominators,
        const std::array<float, kv_heads> & value_scales, unsigned fractional_bits, bool cached = false) {
    if (!rknpu_flash_normalize_i8(math, values, denominators, fractional_bits, query_heads, cached)) return false;
    for (int group = 0; group < kv_heads; ++group) {
        const float scale = std::ldexp(value_scales[group], -int(fractional_bits));
        const int offset = group * group_heads * head_width;
        for (int i = 0; i < group_heads * head_width; ++i) {
            output[offset + i] = values[offset + i] * scale;
        }
    }
    return true;
}

static bool rknpu_flash_combine_pv(rknpu_i32_math & math, int32_t * partial, int band) {
    using op = rknpu_i32_op;
    using step = rknpu_i32_math::step;
    // Keep the low and high digits of both KV groups contiguous for the DPU.
    std::swap_ranges(partial + band, partial + 2 * band, partial + 2 * band);
    const int elements = 2 * band;
    math.set_layout(elements);
    const std::array combine = {step{3, 0, 1, op::add, 128}, step{4, 2, 3, op::add}};
    return math.upload({{0, elements, partial + elements}, {1, elements}, {2, elements, partial}}) &&
           math.run_sequence(elements, combine) && math.read(4, partial, elements);
}

static constexpr int prefill_batch = 14;
static constexpr int prefill_keys = cache_tile;
static constexpr int prefill_score_elements = 2 * rknpu_i32_math::block_size;
// Transposed QK pads M to a power of two. CNA stores M + 1 in 10 bits.
static constexpr int prefill_transposed_qk_max_keys = 512;

static void rknpu_flash_pack_probabilities(int16_t * output, const int32_t * scores, int score_stride,
        int rows, int row, int keys, int live, const uint16_t * mask) {
    constexpr int lanes = 16 / sizeof(int16_t);
    for (int key = 0; key < keys; key += lanes) {
        auto * atom = output + key * rows + row * lanes;
        const int available = std::clamp(live - key, 0, lanes);
        for (int lane = 0; lane < available; ++lane) {
            const int j = key + lane;
            atom[lane] = mask[j] != 0xfc00 ? scores[j * score_stride] : 0;
        }
        std::fill(atom + available, atom + lanes, 0);
    }
}

template <int Groups = kv_heads>
static bool rknpu_flash_prefill_qk_exp(rknpu_i32_math & math, int keys, int count, const int * live,
        const uint16_t * masks, int mask_stride,
        const std::array<std::array<double, query_heads>, prefill_batch> & scales,
        const std::array<std::array<int8_t, prefill_batch * group_heads * head_width>, kv_heads> & query_codes,
        const std::array<std::vector<int8_t>, kv_heads> & key_codes,
        std::array<std::vector<int16_t>, kv_heads> & probabilities, int first_group = 0) {
    constexpr int lanes = 4;
    constexpr int capacity = prefill_score_elements;
    constexpr int32_t masked = std::numeric_limits<int32_t>::min() / 2;
    constexpr int max_heads = prefill_batch * query_heads;
    using op = rknpu_i32_op;
    using step = rknpu_i32_math::step;

    const int last_key = *std::max_element(live, live + count);
    if (last_key < lanes) return false;
    int extent = lanes;
    while (extent < last_key) extent *= 2;
    // Transposed QK writes groups of four heads in the layout used by the softmax reduction.
    std::array<int, max_heads> positions;
    std::array<rknpu_i32_scale, max_heads> gains;
    for (int token = 0; token < count; ++token) {
        std::array<rknpu_i32_scale, query_heads> row{};
        if (!rknpu_flash_score_gains(scales[token], row)) return false;
        std::copy(row.begin(), row.end(), gains.data() + token * query_heads);
    }

    bool broadcast = count == 1 && last_key >= 65;
    for (int key = 0; broadcast && key < last_key; ++key) broadcast = masks[key] == 0;
    std::array<step, max_heads + 2 * rknpu_i32_math::short_exponent_levels + 15> sequence;
    size_t length = 0;
    const int last_group = first_group + Groups;
    int columns = 0, packed_columns = 0;
    std::array<int, kv_heads> query_widths, active_widths;
    std::array<int, 2 * max_heads> order;
    order.fill(-1);
    for (int group = first_group; group < last_group; ++group) {
        const int begin = columns;
        std::array<int, prefill_batch * group_heads> heads;
        const int rows = count * group_heads;
        for (int i = 0; i < rows; ++i) heads[i] = (i / group_heads) * query_heads + group * group_heads + i % group_heads;
        std::sort(heads.begin(), heads.begin() + rows, [&](int a, int b) { return gains[a].shift < gains[b].shift; });
        for (int first = 0; first < rows;) {
            int end = first;
            const unsigned shift = gains[heads[first]].shift;
            do {
                const int column = columns + end - first;
                if (column >= int(order.size())) return false;
                positions[heads[end]] = column;
                order[column] = heads[end];
                ++end;
            } while (end < rows && gains[heads[end]].shift == shift);
            const int span = GGML_PAD(end - first, lanes);
            const int offset = columns * extent;
            auto & command = sequence[length++];
            command = {10, 0, 4, op::multiply_shift, 1, shift, span * extent,
                    broadcast ? columns : offset, offset, offset};
            if (broadcast) command.channel_groups = span / lanes;
            columns += span;
            first = end;
        }
        query_widths[group] = GGML_PAD(columns - begin, 32);
        if (count > 1) columns = begin + query_widths[group];
        active_widths[group] = columns - begin;
        packed_columns += query_widths[group];
    }
    const int elements = columns * extent;
    const int raw_elements = (columns - active_widths[last_group - 1] + query_widths[last_group - 1]) * extent;
    if (raw_elements > capacity || columns > int(order.size())) return false;

    std::array<int32_t, capacity> scores, multipliers, bias;
    std::array<int32_t, capacity / query_heads> mask_bias;
    bool has_bias = count != 1;
    for (int token = 0; token < count; ++token) {
        auto * dest = mask_bias.data() + token * extent;
        const auto * source = masks + token * mask_stride;
        for (int key = 0; key < live[token]; ++key) {
            const uint16_t value = source[key];
            dest[key] = value == 0 ? 0 : value == 0xfc00 ? masked : std::lround(ggml_fp16_to_fp32(value) * 128);
            has_bias |= dest[key] != 0 && dest[key] != masked;
        }
        std::fill(dest + live[token], dest + extent, masked);
    }
    unsigned offset_bits = 22;
    constexpr int64_t max_dot = int64_t(head_width) * 128 * 128;
    if (!has_bias) {
        for (int head = 0; head < count * query_heads; ++head) {
            if (gains[head].multiplier) offset_bits = std::max(offset_bits, gains[head].shift + 1);
        }
    }
    int32_t score_offset = !has_bias && offset_bits <= 27 ? 1 << offset_bits : 0;
    if (score_offset) {
        for (int head = 0; head < count * query_heads; ++head) {
            const auto gain = gains[head];
            if (((int64_t(score_offset) + max_dot) * gain.multiplier >> gain.shift) >= INT32_MAX) {
                score_offset = 0;
                break;
            }
        }
    }
    if (broadcast && !score_offset) {
        broadcast = false;
        for (size_t i = 0; i < length; ++i) {
            sequence[i].b_offset = sequence[i].a_offset;
            sequence[i].channel_groups = 0;
        }
    }
    if (!score_offset) std::fill_n(bias.data(), elements, masked);
    const int multiplier_count = broadcast ? columns : elements;
    std::fill_n(multipliers.data(), multiplier_count, 0);
    for (int column = 0; column < columns; ++column) {
        const int head = order[column];
        if (head < 0) continue;
        const int token = head / query_heads;
        if (broadcast) {
            multipliers[column] = gains[head].multiplier;
            continue;
        }
        const int offset = (column / lanes) * extent * lanes + column % lanes;
        for (int key = 0; key < live[token]; ++key) {
            const int32_t value = mask_bias[token * extent + key];
            if (value == masked) continue;
            if (!score_offset) bias[offset + key * lanes] = value;
            multipliers[offset + key * lanes] = gains[head].multiplier;
        }
    }

    const size_t key_bytes = size_t(extent) * head_width;
    const size_t query_bytes = size_t(packed_columns) * head_width;
    const rknpu_buffer_range upload{0, Groups * key_bytes + query_bytes};
    auto & gemm = math.gemm;
    if (rknpu_buffer_ensure(math.fd, &gemm, upload.size + RKNPU_DMA_PADDING) < 0 ||
            rknpu_buffer_begin_cpu_ranges(math.fd, &gemm, &upload, 1, 0)) return false;
    auto * storage = static_cast<int8_t *>(gemm.ptr);
    std::array<int8_t, prefill_keys * head_width> padded_keys;
    std::array<std::array<uint64_t, 256>, Groups> prefix;
    uint32_t words = 0;
    // A later GEMM can overwrite the preceding group's unused output channels.
    math.set_layout(elements, raw_elements);
    for (int group = first_group, column = 0, packed_column = 0; group < last_group; ++group) {
        const int index = group - first_group;
        const int width = query_widths[group];
        auto * packed_keys = storage + index * key_bytes;
        auto * packed_queries = storage + Groups * key_bytes + size_t(packed_column) * head_width;
        const auto * keys_in = key_codes[group].data();
        if (extent > keys) {
            std::copy_n(keys_in, keys * head_width, padded_keys.data());
            std::fill_n(padded_keys.data() + keys * head_width, (extent - keys) * head_width, 0);
            keys_in = padded_keys.data();
        }
        rknpu_flash_pack_input(packed_keys, keys_in, extent, head_width);
        const std::array<int8_t, head_width> zero_head{};
        for (int n = 0; n < width; ++n) {
            const int id = n < active_widths[group] ? order[column + n] : -1;
            const int row = (id / query_heads) * group_heads + id % group_heads;
            const auto * q = id < 0 ? zero_head.data() : query_codes[group].data() + row * head_width;
            for (int k = 0; k < head_width; k += 32) {
                std::memcpy(packed_queries + rknpu_weight_offset_i8(head_width, n + 1, k + 1), q + k, 32);
            }
        }

        rknpu_matmul_program params{};
        params.m = extent;
        params.k = head_width;
        params.n = width;
        params.input = { gemm.dma_address + index * key_bytes, RKNPU_TYPE_I8, RKNPU_LAYOUT_CUBE, 0 };
        params.weights = { gemm.dma_address + Groups * key_bytes + size_t(packed_column) * head_width, RKNPU_TYPE_I8, RKNPU_LAYOUT_PACKED_WEIGHTS, 0 };
        params.output = { math.data.dma_address + size_t(column) * extent * sizeof(int32_t), RKNPU_TYPE_I32, RKNPU_LAYOUT_CUBE, 0 };
        params.commands = { prefix[index].data(), prefix[index].size(), 0 };
        // The offset is an even integer after scaling, so it cancels in max subtraction.
        params.output_offset = score_offset;
        if (rknpu_encode_matmul(&params) ||
                (index && words != params.commands.word_count)) return false;
        words = params.commands.word_count;
        column += active_widths[group];
        packed_column += width;
    }
    if (broadcast && extent > last_key) {
        sequence[length++] = {10, 2, 2, op::add, 1, 0, (extent - last_key) * columns,
                0, 0, last_key * lanes, unsigned(columns / lanes), 0, 0, unsigned(last_key)};
    }
    if (!score_offset) sequence[length++] = {11, 10, 5, op::add};
    if (rknpu_buffer_end_cpu_ranges(math.fd, &gemm, &upload, 1)) return false;
    const bool uploaded = score_offset ?
            math.upload({{2, elements}, {3, elements, nullptr, -2048}, {4, multiplier_count, multipliers.data()}}) :
            math.upload({{2, elements}, {3, elements, nullptr, -2048},
                         {4, multiplier_count, multipliers.data()}, {5, elements, bias.data()}});
    if (!uploaded ||
            !math.exponentiate_batch<lanes, sequence.size(), Groups>(
                    scores.data(), extent, columns / lanes, 16383, score_offset ? 10 : 11, sequence, length,
                    prefix.data(), words)) return false;
    for (int token = 0; token < count; ++token) {
        for (int head = first_group * group_heads; head < last_group * group_heads; ++head) {
            const int pos = positions[token * query_heads + head];
            const int offset = (pos / lanes) * extent * lanes + pos % lanes;
            rknpu_flash_pack_probabilities(probabilities[head / group_heads].data(), scores.data() + offset, lanes,
                    count * group_heads, token * group_heads + head % group_heads, keys, live[token],
                    masks + token * mask_stride);
        }
    }
    return true;
}

template <size_t Heads>
static bool rknpu_flash_prefill_exp(rknpu_i32_math & math, const int32_t * dot, int keys, int count,
        const int * live, const uint16_t * masks, int mask_stride,
        const std::array<rknpu_i32_scale, Heads> & gains, const std::array<int, Heads> & order,
        std::array<std::vector<int16_t>, kv_heads> & probabilities) {
    using op = rknpu_i32_op;
    using step = rknpu_i32_math::step;
    constexpr int capacity = 2 * rknpu_i32_math::block_size;
    constexpr int32_t masked = std::numeric_limits<int32_t>::min() / 2;
    constexpr int lanes = 4;
    int extent = 1;
    const int last_key = *std::max_element(live, live + count);
    while (extent < last_key) extent *= 2;
    int groups = 0;
    std::array<int, Heads> positions;
    std::array<step, Heads + 2 * rknpu_i32_math::short_exponent_levels + 14> sequence;
    size_t length = 0;
    const int heads = count * query_heads, rows = count * group_heads;
    for (int first = 0; first < heads;) {
        const unsigned shift = gains[order[first]].shift;
        int end = first;
        do {
            positions[order[end]] = (groups * lanes + end - first);
            ++end;
        } while (end < heads && gains[order[end]].shift == shift);
        const int span = GGML_PAD(end - first, lanes) * extent;
        const int offset = groups * lanes * extent;
        sequence[length++] = {10, 0, 5, op::multiply_shift, 1, shift, span, offset, offset, offset};
        groups += span / (lanes * extent);
        first = end;
    }
    const int elements = groups * extent * lanes;
    if (elements > capacity || groups * lanes > 2 * int(Heads)) return false;

    std::array<int32_t, capacity> scores, multipliers, bias;
    std::array<int, 2 * Heads> reverse;
    std::fill_n(reverse.data(), groups * lanes, -1);
    for (int i = 0; i < heads; ++i) reverse[positions[i]] = i;
    std::array<int32_t, capacity / query_heads> mask_bias;
    std::array<int32_t, prefill_keys> padding{};
    for (int token = 0; token < count; ++token) {
        auto * dest = mask_bias.data() + token * extent;
        const auto * src = masks + token * mask_stride;
        for (int j = 0; j < live[token]; ++j) {
            const auto value = src[j];
            dest[j] = value == 0 ? 0 : value == 0xfc00 ? masked : std::lround(ggml_fp16_to_fp32(value) * 128);
        }
        std::fill(dest + live[token], dest + extent, masked);
    }
    for (int group = 0; group < groups; ++group) {
        std::array<int32_t, lanes> multiplier{};
        std::array<const int32_t *, lanes> dots, masks;
        for (int lane = 0; lane < lanes; ++lane) {
            const int id = reverse[group * lanes + lane];
            if (id < 0) {
                dots[lane] = padding.data();
                masks[lane] = padding.data();
            } else {
                const int head = id % query_heads, token = id / query_heads;
                dots[lane] = dot + ((head / group_heads) * rows + token * group_heads + head % group_heads) * keys;
                masks[lane] = mask_bias.data() + token * extent;
                multiplier[lane] = gains[id].multiplier;
            }
        }
        const auto mult = vld1q_s32(multiplier.data());
        const int offset = group * extent * lanes;
        const int vector_end = std::min(keys, extent) / lanes * lanes;
        for (int j = 0; j < vector_end; j += lanes) {
            int32x4x4_t raw, biases;
            for (int lane = 0; lane < lanes; ++lane) {
                biases.val[lane] = vld1q_s32(masks[lane] + j);
                const auto valid = vmvnq_u32(vceqq_s32(biases.val[lane], vdupq_n_s32(masked)));
                raw.val[lane] = vandq_s32(vld1q_s32(dots[lane] + j), vreinterpretq_s32_u32(valid));
            }
            vst4q_s32(scores.data() + offset + j * lanes, raw);
            vst4q_s32(bias.data() + offset + j * lanes, biases);
        }
        for (int j = vector_end; j < extent; ++j) {
            for (int lane = 0; lane < lanes; ++lane) {
                const int dest = offset + j * lanes + lane;
                bias[dest] = masks[lane][j];
                scores[dest] = j < keys && bias[dest] != masked ? dots[lane][j] : 0;
            }
        }
        for (int j = 0; j < extent; ++j) vst1q_s32(multipliers.data() + offset + j * lanes, mult);
    }
    sequence[length++] = {11, 10, 6, op::add};
    math.set_layout(elements);
    if (!math.upload({{0, elements, scores.data()}, {2, elements}, {3, elements, nullptr, -2048},
                      {5, elements, multipliers.data()}, {6, elements, bias.data()}}) ||
            !math.exponentiate_batch<lanes>(scores.data(), extent, groups, 16383, 11, sequence, length)) return false;
    for (int token = 0; token < count; ++token) {
        for (int head = 0; head < query_heads; ++head) {
            const int pos = positions[token * query_heads + head];
            const int offset = (pos / lanes) * extent * lanes + pos % lanes;
            rknpu_flash_pack_probabilities(probabilities[head / group_heads].data(), scores.data() + offset, lanes,
                    count * group_heads, token * group_heads + head % group_heads, keys, live[token],
                    masks + token * mask_stride);
        }
    }
    return true;
}

static bool rknpu_flash_prefill_weights(rknpu_i32_math & math, const int32_t * dot, int keys, int count,
        const int * live, const uint16_t * masks, int mask_stride,
        const std::array<std::array<double, query_heads>, prefill_batch> & scales,
        std::array<std::vector<int16_t>, kv_heads> & probabilities) {
    using op = rknpu_i32_op;
    using step = rknpu_i32_math::step;
    constexpr int max_heads = query_heads * prefill_batch;
    constexpr int capacity = prefill_score_elements;
    constexpr int32_t masked = std::numeric_limits<int32_t>::min() / 2;
    std::array<rknpu_i32_scale, max_heads> gains;
    for (int i = 0; i < count; ++i) {
        std::array<rknpu_i32_scale, query_heads> token{};
        if (!rknpu_flash_score_gains(scales[i], token)) return false;
        std::copy(token.begin(), token.end(), gains.begin() + i * query_heads);
    }
    const int heads = count * query_heads;
    const int rows = count * group_heads;
    const int last_key = *std::max_element(live, live + count);
    const int stride = GGML_PAD(std::max(1, last_key), 8);
    const int elements = heads * stride;
    std::array<int, max_heads> order;
    for (int i = 0; i < heads; ++i) order[i] = i;
    std::sort(order.begin(), order.begin() + heads, [&](int a, int b) { return gains[a].shift < gains[b].shift; });
    if (rknpu_flash_prefill_exp(math, dot, keys, count, live, masks, mask_stride, gains, order, probabilities)) {
        return true;
    }
    std::array<int32_t, capacity> input, multipliers, biases;
    std::array<int32_t, capacity / query_heads> token_bias;
    std::array<step, max_heads + 1> sequence;
    bool has_bias = false;
    for (int token = 0; token < count; ++token) {
        for (int j = 0; j < live[token]; ++j) {
            const uint16_t mask = masks[token * mask_stride + j];
            const int32_t bias = mask == 0 || mask == 0xfc00 ? 0 : std::lround(ggml_fp16_to_fp32(mask) * 128);
            token_bias[token * stride + j] = bias;
            has_bias |= bias != 0;
        }
        std::fill_n(token_bias.data() + token * stride + live[token], stride - live[token], 0);
    }
    size_t length = 0;
    for (int first = 0; first < heads;) {
        const auto shift = gains[order[first]].shift;
        int end = first;
        do {
            const int head = order[end] % query_heads;
            const int token = order[end] / query_heads;
            const auto * row = dot + ((head / group_heads) * rows + token * group_heads + head % group_heads) * keys;
            const int offset = end * stride;
            std::copy_n(row, stride, input.data() + offset);
            std::fill_n(multipliers.data() + offset, stride, gains[order[end]].multiplier);
            if (has_bias) std::copy_n(token_bias.data() + token * stride, stride, biases.data() + offset);
            ++end;
        } while (end < heads && gains[order[end]].shift == shift);
        const int offset = first * stride;
        sequence[length++] = {3, 0, 1, op::multiply_shift, 1, shift, (end - first) * stride, offset, offset, offset};
        first = end;
    }
    math.set_layout(elements);
    if (has_bias) sequence[length++] = {4, 3, 2, op::add};
    const bool uploaded = has_bias ?
            math.upload({{0, elements, input.data()}, {1, elements, multipliers.data()}, {2, elements, biases.data()}}) :
            math.upload({{0, elements, input.data()}, {1, elements, multipliers.data()}});
    if (!uploaded || !math.run_chain(elements, sequence, length) ||
            !math.read(has_bias ? 4 : 3, input.data(), elements)) return false;

    int extent = 1;
    while (extent < last_key) extent *= 2;
    std::array<int32_t, capacity> scores;
    for (int i = 0; i < heads; ++i) {
        const int head = order[i] % query_heads, token = order[i] / query_heads;
        for (int j = 0; j < extent; ++j) {
            scores[(token * extent + j) * query_heads + head] =
                    j < live[token] && masks[token * mask_stride + j] != 0xfc00 ? input[i * stride + j] : masked;
        }
    }
    if (!math.exponentiate_batch<query_heads>(scores.data(), extent, count, 16383)) return false;
    for (int token = 0; token < count; ++token) {
        for (int group = 0; group < kv_heads; ++group) {
            for (int head = 0; head < group_heads; ++head) {
                const int offset = token * extent * query_heads + group * group_heads + head;
                rknpu_flash_pack_probabilities(probabilities[group].data(), scores.data() + offset, query_heads,
                        rows, token * group_heads + head, keys, live[token], masks + token * mask_stride);
            }
        }
    }
    return true;
}

static const rknpu_buffer_object * rknpu_flash_resident_values(int fd, rknpu_i32_math::kv_codes & cache,
        int live, int keys, int columns) {
    constexpr int channel_tile = 16, key_tile = 32;
    const size_t weight_bytes = size_t(keys) * columns * sizeof(int16_t);
    auto & weights = cache.value_weights;
    const int alloc = rknpu_buffer_ensure(fd, &weights, kv_heads * weight_bytes + RKNPU_DMA_PADDING);
    if (alloc < 0) {
        cache.value_width = 0;
        return nullptr;
    }
    const bool rebuild = alloc || cache.value_width != keys;
    const bool changed = rebuild || std::any_of(cache.updated_from.begin(), cache.updated_from.end(),
            [live](int first) { return first < live; });
    if (!changed) return &weights;
    const rknpu_buffer_range upload{0, kv_heads * weight_bytes};
    if (rknpu_buffer_begin_cpu_ranges(fd, &weights, &upload, 1, 0)) {
        cache.value_width = 0;
        return nullptr;
    }
    for (int group = 0; group < kv_heads; ++group) {
        auto * dest = static_cast<int16_t *>(weights.ptr) + size_t(group) * keys * columns;
        const auto * source = cache.packed_values[group].data();
        const int changed_from = rebuild ? 0 : cache.updated_from[group];
        if (changed_from == 0) {
            std::memcpy(dest, source, weight_bytes);
        } else if (changed_from < live) {
            const int begin = changed_from / key_tile * key_tile;
            const int end = GGML_PAD(live, key_tile);
            for (int d = 0; d < head_width; d += channel_tile) {
                const size_t offset = d * keys + begin * channel_tile;
                std::copy_n(source + offset, (end - begin) * channel_tile, dest + offset);
            }
        }
    }
    if (rknpu_buffer_end_cpu_ranges(fd, &weights, &upload, 1)) {
        cache.value_width = 0;
        return nullptr;
    }
    cache.value_width = keys;
    return &weights;
}

static bool rknpu_flash_prefill_i8(rknpu_i32_math & math, const ggml_tensor * q, const ggml_tensor * mask,
        float * output, const std::vector<int> & live, double attention_scale, unsigned fractional_bits,
        int packed_keys, int value_columns, const std::array<std::vector<int8_t>, kv_heads> & key_codes,
        const std::array<std::vector<int8_t>, kv_heads> & value_codes, const std::array<float, kv_heads> & key_scales,
        const std::array<float, kv_heads> & value_scales, int worker_index, int worker_count,
        const std::array<std::vector<int16_t>, kv_heads> * cached_values = nullptr, const rknpu_buffer_object * resident_values = nullptr) {
    if (!math.ensure(prefill_score_elements + 4 * prefill_batch * query_heads)) return false;
    const auto * masks = static_cast<const uint16_t *>(mask->data);
    std::array<std::array<int8_t, prefill_batch * group_heads * head_width>, kv_heads> query_codes;
    std::array<std::array<double, query_heads>, prefill_batch> scales;
    auto & dot = math.attention_dot;
    auto & partial = math.prefill_partial;
    auto & probabilities = math.prefill_probabilities;
    auto & packed_values = math.prefill_values;
    dot.resize(size_t(prefill_batch) * query_heads * packed_keys);
    partial.resize(size_t(prefill_batch) * query_heads * value_columns);
    for (int group = 0; group < kv_heads; ++group) {
        probabilities[group].resize(size_t(prefill_batch) * group_heads * packed_keys);
        if (!cached_values) packed_values[group].resize(size_t(packed_keys) * value_columns);
    }
    std::array<int32_t, prefill_batch * query_heads * head_width> values;
    std::array<int32_t, prefill_batch * query_heads> denominators;
    int previous_keys = 0;
    const bool direct_values = q->ne[1] == 1;

    const int batch_size = worker_count > 1 && packed_keys <= 128 ? 11 : prefill_batch;
    for (int start = 0, batch = 0; start < int(live.size()); ++batch) {
        const int remaining = int(live.size()) - start;
        int count = std::min(batch_size, remaining);
        const int max_live = *std::max_element(live.begin() + start, live.begin() + start + count);
        int extent = 8;
        while (extent < max_live) extent *= 2;
        count = std::min(count, prefill_score_elements / (query_heads * extent));
        if (batch % worker_count != worker_index) {
            start += count;
            continue;
        }
        const int keys = GGML_PAD(std::max(1, *std::max_element(live.begin() + start, live.begin() + start + count)), 32);
        const bool reuse_values = keys == previous_keys;
        if (!cached_values && direct_values) {
            for (int group = 0; group < kv_heads; ++group) {
                auto * dest = packed_values[group].data();
                const auto * source = value_codes[group].data();
                rknpu_flash_pack_value_rows(dest, source, keys, 0, keys);
                rknpu_flash_pack_value_sum(dest, keys, value_columns);
            }
        } else if (!cached_values && !reuse_values) {
            for (int group = 0; group < kv_heads; ++group) {
                for (int v = 0; v < value_columns; ++v) {
                    for (int k = 0; k < keys; k += 32) {
                        auto * tile = packed_values[group].data() + rknpu_weight_offset_i16(keys, v + 1, k + 1);
                        std::copy_n(value_codes[group].data() + v * packed_keys + k, 32, tile);
                    }
                }
            }
            previous_keys = keys;
        }
        const int rows = count * group_heads;
        const int band = rows * value_columns;
        for (int i = 0; i < count; ++i) {
            const int offset = i * group_heads * head_width;
            const std::array codes{query_codes[0].data() + offset, query_codes[1].data() + offset};
            if (live[start + i] == 0) {
                for (auto * group : codes) std::fill_n(group, group_heads * head_width, 0);
                scales[i].fill(0.0);
            } else if (!rknpu_flash_quantize_query(q, start + i, attention_scale, key_scales, codes, scales[i])) {
                return false;
            }
        }
        const auto * masks_for_tile = masks + start * mask->ne[0];
        const auto qk_exp = [&](auto groups, rknpu_i32_math & device, int group) {
            return rknpu_flash_prefill_qk_exp<decltype(groups)::value>(device, keys, count, live.data() + start,
                    masks_for_tile, mask->ne[0], scales, query_codes, key_codes, probabilities, group);
        };
        const bool transposed_qk = keys <= prefill_transposed_qk_max_keys;
        bool parallel_qk = false;
        if (transposed_qk && direct_values && keys >= 128 && !std::getenv("RKNPU_CORE_MASK")) {
            auto & child = math.prefill_workers[0];
            auto & thread = math.prefill_threads[0];
            if (!child) {
                const int fd = rknpu_device_open();
                if (fd >= 0) child = std::make_unique<rknpu_i32_math>(fd);
            }
            if (child && child->ensure(prefill_score_elements + 4 * prefill_batch * query_heads)) {
                if (!thread) {
                    const int cpu = sched_getcpu();
                    thread = std::make_unique<rknpu_cpu_worker>([cpu] {
                        if (cpu >= 4 && cpu <= 7) {
                            cpu_set_t set;
                            CPU_ZERO(&set);
                            CPU_SET(4 + (cpu - 4 + 1) % 4, &set);
                            pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
                        }
                    });
                }
                using single_group = std::integral_constant<int, 1>;
                bool other = false;
                thread->submit([&] { other = qk_exp(single_group{}, *child, 0); });
                parallel_qk = qk_exp(single_group{}, math, 1);
                thread->wait();
                parallel_qk = parallel_qk && other;
            }
        }
        if (!parallel_qk && (!transposed_qk || !qk_exp(std::integral_constant<int, kv_heads>{}, math, 0))) {
            if (!rknpu_flash_matmul_pair(math, rows, head_width, keys,
                    query_codes[0].data(), key_codes[0].data(), dot.data(),
                    query_codes[1].data(), key_codes[1].data(), dot.data() + rows * keys)) return false;

            if (!rknpu_flash_prefill_weights(math, dot.data(), keys, count, live.data() + start,
                    masks + start * mask->ne[0], mask->ne[0], scales, probabilities)) return false;
        }
        const auto & values_for_pv = cached_values ? *cached_values : packed_values;
        if (!rknpu_flash_matmul_pair(math, rows, keys, value_columns,
                probabilities[0].data(), values_for_pv[0].data(), partial.data(),
                probabilities[1].data(), values_for_pv[1].data(), partial.data() + band, reuse_values, resident_values)) return false;
        for (int i = 0; i < count; ++i) {
            for (int head = 0; head < query_heads; ++head) {
                const auto * row = partial.data() + ((head / group_heads) * rows + i * group_heads + head % group_heads) * value_columns;
                const int dest = i * query_heads + head;
                std::copy_n(row, head_width, values.data() + dest * head_width);
                denominators[dest] = live[start + i] == 0 ? 1 : row[head_width];
            }
        }
        if (!rknpu_flash_normalize_i8(math, values, denominators, fractional_bits, count * query_heads)) return false;
        for (int i = 0; i < count; ++i) {
            if (live[start + i] == 0) {
                std::fill_n(output + (start + i) * query_heads * head_width, query_heads * head_width, 0.0f);
                continue;
            }
            for (int group = 0; group < kv_heads; ++group) {
                const int offset = ((start + i) * query_heads + group * group_heads) * head_width;
                const auto * source = values.data() + (i * query_heads + group * group_heads) * head_width;
                const float scale = std::ldexp(value_scales[group], -int(fractional_bits));
                for (int n = 0; n < group_heads * head_width; ++n) output[offset + n] = source[n] * scale;
            }
        }
        start += count;
    }
    return true;
}

static void rknpu_flash_pack_v8(int8_t * dst, const int8_t * src) {
    constexpr int stride = 32;
    const auto a = vtrn_s8(vld1_s8(src), vld1_s8(src + head_width));
    const auto b = vtrn_s8(vld1_s8(src + 2 * head_width), vld1_s8(src + 3 * head_width));
    const auto c = vtrn_s8(vld1_s8(src + 4 * head_width), vld1_s8(src + 5 * head_width));
    const auto d = vtrn_s8(vld1_s8(src + 6 * head_width), vld1_s8(src + 7 * head_width));
    for (int i = 0; i < 2; ++i) {
        const auto ab = vtrn_s16(vreinterpret_s16_s8(a.val[i]), vreinterpret_s16_s8(b.val[i]));
        const auto cd = vtrn_s16(vreinterpret_s16_s8(c.val[i]), vreinterpret_s16_s8(d.val[i]));
        for (int j = 0; j < 2; ++j) {
            const auto column = vtrn_s32(vreinterpret_s32_s16(ab.val[j]), vreinterpret_s32_s16(cd.val[j]));
            vst1_s8(dst + (i + 2 * j) * stride, vreinterpret_s8_s32(column.val[0]));
            vst1_s8(dst + (i + 2 * j + 4) * stride, vreinterpret_s8_s32(column.val[1]));
        }
    }
}

static bool rknpu_flash_decode_weights(rknpu_i32_math & math, rknpu_i32_math::kv_codes & cache,
        int keys, int live, bool values) {
    constexpr int block = 32;
    const size_t group_bytes = size_t(keys) * head_width;
    const auto allocated = rknpu_buffer_ensure(math.fd, &cache.decode_weights, kv_heads * group_bytes + RKNPU_DMA_PADDING);
    if (allocated < 0) return false;
    const bool rebuild = allocated || cache.decode_width != keys;
    const int end = rebuild ? keys : GGML_PAD(live, block);
    std::array<rknpu_buffer_range, kv_heads * (head_width / block)> ranges;
    unsigned count = 0;
    for (int group = 0; group < kv_heads; ++group) {
        if (!rebuild && cache.updated_from[group] >= live) continue;
        const int first = rebuild ? 0 : cache.updated_from[group] / block * block;
        const size_t offset = group * group_bytes;
        if (rebuild) {
            ranges[count++] = {offset, group_bytes};
        } else if (values) {
            for (int channel = 0; channel < head_width; channel += block) {
                ranges[count++] = {offset + size_t(channel) * keys + size_t(first) * block,
                        size_t(end - first) * block};
            }
        } else {
            ranges[count++] = {offset + size_t(first) * head_width, size_t(end - first) * head_width};
        }
    }
    if (!count) return true;
    cache.decode_width = 0;
    // The BSP submits synchronously and the device only reads these weights.
    if (!rknpu_submit_parallel_supported() &&
            rknpu_buffer_begin_cpu_ranges(math.fd, &cache.decode_weights, ranges.data(), count, 0)) return false;
    for (int group = 0; group < kv_heads; ++group) {
        if (!rebuild && cache.updated_from[group] >= live) continue;
        const int first = rebuild ? 0 : cache.updated_from[group] / block * block;
        auto * dest = static_cast<int8_t *>(cache.decode_weights.ptr) + group * group_bytes;
        const auto * codes = cache.codes[group].data();
        if (!values) {
            rknpu_flash_pack_i8_weights(dest + size_t(first) * head_width,
                    codes + size_t(first) * head_width, head_width, end - first);
            continue;
        }
        for (int base = first; base < end; base += block) {
            for (int channel = 0; channel < head_width; channel += 8) {
                auto * tile = dest + (channel / block) * block * keys + base * block + channel % block * block;
                for (int row = 0; row < block; row += 8) {
                    rknpu_flash_pack_v8(tile + row, codes + (base + row) * head_width + channel);
                }
            }
        }
    }
    if (rknpu_buffer_end_cpu_ranges(math.fd, &cache.decode_weights, ranges.data(), count)) return false;
    cache.decode_width = keys;
    return true;
}

static bool rknpu_flash_decode_lut_prepare(rknpu_i32_math & math) {
    if (!math.decode_exp) math.decode_exp = rknpu_f16_exp_batch_create(math.fd);
    if (!math.decode_exp) return false;
    constexpr uint16_t minus_zero = 0x8000, minus_sixteen = 0xcc00;
    constexpr int entries = GGML_PAD(minus_sixteen - minus_zero + 1, 8);
    auto & codes = math.decode_exp_codes;
    if (codes.empty()) {
        std::array<ggml_fp16_t, entries> inputs, weights;
        for (int i = 0; i < entries; ++i) inputs[i] = std::min<int>(minus_sixteen, minus_zero + i);
        if (rknpu_f16_exp_batch_run(math.decode_exp, inputs.data(), weights.data(), entries)) return false;
        codes.resize(entries);
        for (int i = 0; i < entries; ++i) {
            const float value = ggml_fp16_to_fp32(weights[i]);
            if (!(value >= 0 && value <= 1.01f)) {
                codes.clear();
                return false;
            }
            codes[i] = std::min(127, int(std::round(value * 127)));
        }
        math.decode_exp_zero_tail = std::none_of(codes.begin() + 0x4600, codes.end(), [](int8_t code) { return code != 0; });
    }
    return true;
}

__attribute__((optimize("fp-contract=off")))
static bool rknpu_flash_decode_lut(const std::vector<int8_t> & codes, const int32_t * dots, const uint16_t * mask,
        int live, int keys, const std::array<double, query_heads> & scales, int8_t * probabilities, int first, int last) {
    constexpr float lower = -16;
    std::array<float, decode_slots> scores, bias;
    const bool has_bias = std::any_of(mask, mask + live, [](uint16_t value) { return (value & 0x7fff) != 0; });
    // Scores at or below -6 round to zero in the INT8 exponent table.
    constexpr int zero_cutoff = 0x4600;
    if (!has_bias && std::none_of(codes.begin() + zero_cutoff, codes.end(),
                    [](int8_t code) { return code != 0; })) {
        const int vector_end = live & ~15;
        const auto floor = vdupq_n_f32(lower);
        for (int head = first; head < last; ++head) {
            const auto * dot = dots + head * keys;
            auto * dest = probabilities + head * keys;
            const float scale = scales[head];
            if (!(scale > 0 && std::isfinite(scale))) return false;
            const auto gain = vdupq_n_f32(scale);
            int32x4_t max_a = vdupq_n_s32(INT32_MIN), max_b = max_a, max_c = max_a, max_d = max_a;
            for (int j = 0; j < vector_end; j += 16) {
                max_a = vmaxq_s32(max_a, vld1q_s32(dot + j));
                max_b = vmaxq_s32(max_b, vld1q_s32(dot + j + 4));
                max_c = vmaxq_s32(max_c, vld1q_s32(dot + j + 8));
                max_d = vmaxq_s32(max_d, vld1q_s32(dot + j + 12));
            }
            int32_t max_dot = vmaxvq_s32(vmaxq_s32(vmaxq_s32(max_a, max_b), vmaxq_s32(max_c, max_d)));
            for (int j = vector_end; j < live; ++j) max_dot = std::max(max_dot, dot[j]);
            const float peak = float(max_dot) * scale;
            if (!std::isfinite(peak)) return false;
            const auto maximum = vdupq_n_f32(peak);
            const auto write_codes = [&](int index, int32x4_t dots) {
                const auto scores = vmulq_f32(vcvtq_f32_s32(dots), gain);
                const auto shifted = vmaxq_f32(vsubq_f32(scores, maximum), floor);
                const auto half = vand_u16(vreinterpret_u16_f16(vcvt_f16_f32(shifted)), vdup_n_u16(0x7fff));
                dest[index] = codes[vget_lane_u16(half, 0)];
                dest[index + 1] = codes[vget_lane_u16(half, 1)];
                dest[index + 2] = codes[vget_lane_u16(half, 2)];
                dest[index + 3] = codes[vget_lane_u16(half, 3)];
            };
            for (int j = 0; j < vector_end; j += 16) {
                const auto a = vld1q_s32(dot + j), b = vld1q_s32(dot + j + 4);
                const auto c = vld1q_s32(dot + j + 8), d = vld1q_s32(dot + j + 12);
                const int32_t tile_max = vmaxvq_s32(vmaxq_s32(vmaxq_s32(a, b), vmaxq_s32(c, d)));
                if (float(tile_max) * scale - peak <= -6.0f) {
                    vst1q_s8(dest + j, vdupq_n_s8(0));
                } else {
                    write_codes(j, a);
                    write_codes(j + 4, b);
                    write_codes(j + 8, c);
                    write_codes(j + 12, d);
                }
            }
            for (int j = vector_end; j < live; ++j) {
                const auto half = ggml_fp32_to_fp16(std::max(dot[j] * scale - peak, lower));
                dest[j] = codes[half & 0x7fff];
            }
            std::fill_n(dest + live, keys - live, 0);
        }
        return true;
    }
    if (has_bias) {
        for (int i = 0; i < live; ++i) bias[i] = ggml_fp16_to_fp32(mask[i]);
    }
    for (int head = first; head < last; ++head) {
        const auto * dot = dots + head * keys;
        const auto gain = vdupq_n_f32(scales[head]);
        float32x4_t maxima = vdupq_n_f32(-INFINITY);
        int j = 0;
        for (; j + 4 <= live; j += 4) {
            auto score = vmulq_f32(vcvtq_f32_s32(vld1q_s32(dot + j)), gain);
            if (has_bias) score = vaddq_f32(score, vld1q_f32(bias.data() + j));
            maxima = vmaxq_f32(maxima, score);
            vst1q_f32(scores.data() + j, score);
        }
        float peak = vmaxvq_f32(maxima);
        for (; j < live; ++j) {
            scores[j] = dot[j] * float(scales[head]) + (has_bias ? bias[j] : 0);
            peak = std::max(peak, scores[j]);
        }
        if (!std::isfinite(peak)) return false;
        auto * dest = probabilities + head * keys;
        const auto maximum = vdupq_n_f32(peak);
        const auto floor = vdupq_n_f32(lower);
        for (j = 0; j + 4 <= live; j += 4) {
            const auto shifted = vmaxq_f32(vsubq_f32(vld1q_f32(scores.data() + j), maximum), floor);
            const auto half = vand_u16(vreinterpret_u16_f16(vcvt_f16_f32(shifted)), vdup_n_u16(0x7fff));
            dest[j] = codes[vget_lane_u16(half, 0)];
            dest[j + 1] = codes[vget_lane_u16(half, 1)];
            dest[j + 2] = codes[vget_lane_u16(half, 2)];
            dest[j + 3] = codes[vget_lane_u16(half, 3)];
        }
        for (; j < live; ++j) {
            const auto half = ggml_fp32_to_fp16(std::max(scores[j] - peak, lower));
            dest[j] = codes[half & 0x7fff];
        }
        std::fill_n(dest + live, keys - live, 0);
        if (has_bias) {
            for (int j = 0; j < live; ++j) {
                if (mask[j] == 0xfc00) dest[j] = 0;
            }
        }
    }
    return true;
}

__attribute__((optimize("fp-contract=off")))
static bool rknpu_flash_decode_lut_cube(const int32_t * dots, int live, int keys, const double * scales,
        const int8_t * codes, bool skip_zero, int8_t * probabilities, int32_t * denominators) {
    const int vector_end = live & ~3;
    std::array<int32x4_t, group_heads> max_dots;
    max_dots.fill(vdupq_n_s32(INT32_MIN));
    for (int j = 0; j < vector_end; j += 4) {
        for (int h = 0; h < group_heads; ++h) {
            max_dots[h] = vmaxq_s32(max_dots[h], vld1q_s32(dots + j * group_heads + h * 4));
        }
    }
    std::array<float32x4_t, group_heads> gain, peak;
    std::array<int32x4_t, group_heads> sums;
    sums.fill(vdupq_n_s32(0));
    for (int h = 0; h < group_heads; ++h) {
        const float scale = scales[h];
        int32_t max_dot = vmaxvq_s32(max_dots[h]);
        for (int j = vector_end; j < live; ++j) {
            max_dot = std::max(max_dot, dots[vector_end * group_heads + h * 4 + j - vector_end]);
        }
        const float actual_peak = float(max_dot) * scale;
        if (!(scale > 0 && std::isfinite(actual_peak))) return false;
        gain[h] = vdupq_n_f32(scale);
        peak[h] = vdupq_n_f32(actual_peak);
    }
    constexpr int block = 16;
    const auto floor = vdupq_n_f32(-16.0f);
    const auto sign = vdup_n_u16(0x7fff);
    for (int base = 0; base < keys; base += block) {
        for (int h = 0; h < group_heads; ++h) {
            auto * dest = probabilities + base * group_heads + h * block;
            const auto read = [&](int row) { return vld1q_s32(dots + row * group_heads + h * 4); };
            if (skip_zero && base + block <= live) {
                const auto m = vmaxq_s32(vmaxq_s32(read(base), read(base + 4)),
                        vmaxq_s32(read(base + 8), read(base + 12)));
                const float max_value = float(vmaxvq_s32(m)) * vgetq_lane_f32(gain[h], 0);
                if (max_value - vgetq_lane_f32(peak[h], 0) <= -6.0f) {
                    vst1q_s8(dest, vdupq_n_s8(0));
                    continue;
                }
            }
            int j = 0;
            for (; j < block && base + j < vector_end; j += 4) {
                const auto scores = vmulq_f32(vcvtq_f32_s32(read(base + j)), gain[h]);
                const auto shifted = vmaxq_f32(vsubq_f32(scores, peak[h]), floor);
                const auto half = vand_u16(vreinterpret_u16_f16(vcvt_f16_f32(shifted)), sign);
                dest[j] = codes[vget_lane_u16(half, 0)];
                dest[j + 1] = codes[vget_lane_u16(half, 1)];
                dest[j + 2] = codes[vget_lane_u16(half, 2)];
                dest[j + 3] = codes[vget_lane_u16(half, 3)];
            }
            for (; j < block && base + j < live; ++j) {
                const float score = dots[vector_end * group_heads + h * 4 + base + j - vector_end] *
                        vgetq_lane_f32(gain[h], 0);
                const auto half = ggml_fp32_to_fp16(std::max(score - vgetq_lane_f32(peak[h], 0), -16.0f));
                dest[j] = codes[half & 0x7fff];
            }
            std::fill_n(dest + j, block - j, 0);
            sums[h] = vpadalq_s16(sums[h], vpaddlq_s8(vld1q_s8(dest)));
        }
    }
    for (int h = 0; h < group_heads; ++h) {
        denominators[h] = vaddvq_s32(sums[h]);
    }
    return true;
}

static bool rknpu_flash_prefill_long(rknpu_i32_math & math, const ggml_tensor * q, const ggml_tensor * mask,
        float * output, const std::vector<int> & live, double attention_scale, int packed_keys,
        const std::array<std::vector<int8_t>, kv_heads> & key_codes,
        const std::array<std::vector<int8_t>, kv_heads> & value_codes,
        const std::array<float, kv_heads> & key_scales, const std::array<float, kv_heads> & value_scales,
        int worker_index, int workers) {
    constexpr int batch_size = 16;
    const int value_tile = std::min(packed_keys, 2048);
    const auto * masks = static_cast<const uint16_t *>(mask->data);
    if (!math.ensure(batch_size * query_heads * head_width) || !rknpu_flash_decode_lut_prepare(math)) return false;
    std::array<std::array<int8_t, batch_size * group_heads * head_width>, kv_heads> query_codes;
    std::array<std::array<double, query_heads>, batch_size> scales;
    std::array<int32_t, batch_size * query_heads * head_width> values, pv, partial;
    std::array<int32_t, batch_size * query_heads> sums;
    std::vector<int8_t> probabilities(size_t(batch_size) * query_heads * packed_keys);
    std::vector<int32_t> dots(size_t(batch_size) * query_heads * packed_keys);
    std::vector<int8_t> value_input(size_t(batch_size) * query_heads * value_tile);
    const size_t group_bytes = size_t(packed_keys) * head_width;
    const rknpu_buffer_range kv_range{0, kv_heads * group_bytes};
    auto & key_weights = math.prefill_keys;
    auto & value_weights = math.prefill_values_packed;
    if (rknpu_buffer_ensure(math.fd, &key_weights, kv_range.size + RKNPU_DMA_PADDING) < 0 ||
            rknpu_buffer_ensure(math.fd, &value_weights, kv_range.size + RKNPU_DMA_PADDING) < 0 ||
            rknpu_buffer_begin_cpu_ranges(math.fd, &key_weights, &kv_range, 1, 0) ||
            rknpu_buffer_begin_cpu_ranges(math.fd, &value_weights, &kv_range, 1, 0)) return false;
    for (int group = 0; group < kv_heads; ++group) {
        auto * k = static_cast<int8_t *>(key_weights.ptr) + group * group_bytes;
        rknpu_flash_pack_i8_weights(k, key_codes[group].data(), head_width, packed_keys);
    }
    for (int base = 0; base < packed_keys; base += value_tile) {
        const int width = std::min(value_tile, packed_keys - base);
        auto * tile_base = static_cast<int8_t *>(value_weights.ptr) + size_t(base) * head_width * kv_heads;
        for (int group = 0; group < kv_heads; ++group) {
            auto * v = tile_base + size_t(group) * width * head_width;
            for (int row = 0; row < width; row += 32) {
                for (int c = 0; c < head_width; c += 8) {
                    auto * tile = v + (c / 32) * 32 * width + row * 32 + c % 32 * 32;
                    for (int r = 0; r < 32; r += 8) {
                        rknpu_flash_pack_v8(tile + r, value_codes[group].data() + (base + row + r) * head_width + c);
                    }
                }
            }
        }
    }
    if (rknpu_buffer_end_cpu_ranges(math.fd, &value_weights, &kv_range, 1) ||
            rknpu_buffer_end_cpu_ranges(math.fd, &key_weights, &kv_range, 1)) return false;

    for (int start = worker_index * batch_size; start < int(live.size()); start += workers * batch_size) {
        const int count = std::min(batch_size, int(live.size()) - start);
        const int rows = count * group_heads;
        const int dot_group = rows * packed_keys;
        for (int token = 0; token < count; ++token) {
            const int offset = token * group_heads * head_width;
            if (!rknpu_flash_quantize_query(q, start + token, attention_scale, key_scales,
                    {query_codes[0].data() + offset, query_codes[1].data() + offset}, scales[token])) return false;
        }

        if (!rknpu_flash_matmul_pair<int8_t>(math, rows, head_width, packed_keys,
                query_codes[0].data(), nullptr, dots.data(),
                query_codes[1].data(), nullptr, dots.data() + dot_group, false, &key_weights)) return false;
        for (int token = 0; token < count; ++token) {
            const int offset = token * group_heads * packed_keys;
            const int active = live[start + token];
            const auto * mask_row = masks + (start + token) * mask->ne[0];
            for (int group = 0; group < kv_heads; ++group) {
                const int group_offset = offset + group * dot_group;
                auto * weights = probabilities.data() + group_offset;
                std::array<double, query_heads> group_scales{};
                std::copy_n(scales[token].data() + group * group_heads, group_heads, group_scales.data());
                if (!active) {
                    std::fill_n(weights, group_heads * packed_keys, 0);
                } else if (!rknpu_flash_decode_lut(math.decode_exp_codes, dots.data() + group_offset, mask_row,
                        active, packed_keys, group_scales, weights, 0, group_heads)) {
                    return false;
                }
                for (int h = 0; h < group_heads; ++h) {
                    const auto * row = weights + h * packed_keys;
                    auto sum = vdupq_n_s32(0);
                    for (int key = 0; key < packed_keys; key += 16) {
                        sum = vpadalq_s16(sum, vpaddlq_s8(vld1q_s8(row + key)));
                    }
                    sums[token * query_heads + group * group_heads + h] = std::max(1, vaddvq_s32(sum));
                }
            }
        }
        for (int base = 0; base < packed_keys; base += value_tile) {
            const int width = std::min(value_tile, packed_keys - base);
            auto weights = value_weights;
            weights.dma_address += size_t(base) * head_width * kv_heads;
            const auto * input = probabilities.data();
            if (width != packed_keys) {
                for (int row = 0; row < count * query_heads; ++row) {
                    std::copy_n(input + row * packed_keys + base, width, value_input.data() + row * width);
                }
                input = value_input.data();
            }
            auto * result = base == 0 ? pv.data() : partial.data();
            if (!rknpu_flash_matmul_pair<int8_t>(math, rows, width, head_width, input, nullptr,
                    result, input + rows * width, nullptr, result + rows * head_width, false, &weights)) return false;
            if (base != 0) {
                for (int i = 0; i < count * query_heads * head_width; i += 4) {
                    vst1q_s32(pv.data() + i, vaddq_s32(vld1q_s32(pv.data() + i), vld1q_s32(partial.data() + i)));
                }
            }
        }
        for (int token = 0; token < count; ++token) {
            for (int group = 0; group < kv_heads; ++group) {
                const int input = (group * rows + token * group_heads) * head_width;
                const int dest = (token * query_heads + group * group_heads) * head_width;
                std::copy_n(pv.data() + input, group_heads * head_width, values.data() + dest);
            }
        }
        constexpr int fractional_bits = 7;
        if (!rknpu_flash_normalize_i8(math, values, sums, fractional_bits, count * query_heads, true)) return false;
        for (int token = 0; token < count; ++token) {
            for (int group = 0; group < kv_heads; ++group) {
                const int offset = (token * query_heads + group * group_heads) * head_width;
                const float scale = std::ldexp(value_scales[group], -fractional_bits);
                for (int c = 0; c < group_heads * head_width; c += 4) {
                    const auto result = vmulq_n_f32(vcvtq_f32_s32(vld1q_s32(values.data() + offset + c)), scale);
                    vst1q_f32(output + start * query_heads * head_width + offset + c, result);
                }
            }
        }
    }
    return true;
}

static bool rknpu_flash_decode_weights_i32(rknpu_i32_math & math, const int32_t * dot, const uint16_t * mask,
        int live, int keys, const std::array<double, query_heads> & scales, int8_t * probabilities) {
    constexpr unsigned weight_max = 127;
    if (!math.ensure(2 * rknpu_i32_math::block_size)) return false;
    std::fill_n(probabilities, size_t(keys) * query_heads, 0);
    constexpr int lanes = 4;
    constexpr int32_t masked = std::numeric_limits<int32_t>::min() / 2;
    int extent = 1;
    while (extent < live) extent *= 2;
    std::vector<int32_t> scores(size_t(extent) * query_heads, masked);
    for (int head = 0; head < query_heads; ++head) {
        for (int j = 0; j < live; ++j) {
            if (mask[j] == 0xfc00) continue;
            const double score = (dot[head * keys + j] * scales[head] + ggml_fp16_to_fp32(mask[j])) * 128;
            if (!std::isfinite(score) || std::abs(score) > (1 << 27)) return false;
            scores[(head / lanes) * extent * lanes + j * lanes + head % lanes] = std::lround(score);
        }
    }
    // Keep the DPU reductions within the supported INT32 buffer span.
    constexpr int max_extent_log2 = 12;
    static_assert(decode_slots == (1 << max_extent_log2));
    const int batches = std::min(query_heads / lanes, 2 * rknpu_i32_math::block_size / (extent * lanes));
    const int elements = batches * extent * lanes;
    for (int head = 0; head < query_heads; head += batches * lanes) {
        auto * group = scores.data() + head * extent;
        std::array<rknpu_i32_math::step, 2 * max_extent_log2 + 10> sequence;
        math.set_layout(elements);
        if (!math.upload({{0, elements, group}, {2, elements}, {3, elements, nullptr, -2048}}) ||
                !math.exponentiate_batch<lanes>(group, extent, batches, weight_max, 0, sequence, 0)) return false;
    }
    for (int head = 0; head < query_heads; ++head) {
        for (int j = 0; j < live; ++j) {
            if (mask[j] != 0xfc00) {
                probabilities[head * keys + j] = scores[(head / lanes) * extent * lanes + j * lanes + head % lanes];
            }
        }
    }
    return true;
}

static bool rknpu_flash_decode_full(rknpu_i32_math & math, const ggml_tensor * q, const uint16_t * mask,
        const ggml_tensor * k, const ggml_tensor * v, int live, int keys, double scale, float * output,
        rknpu_i32_math::kv_cache & cache, bool overlap = true) {
    auto & probabilities = math.decode_probabilities;
    probabilities.resize(size_t(keys) * query_heads);
    bool values_ready = true;
    bool packed_probabilities = false;
    std::array<int32_t, query_heads> denominators;
    if (!math.decode_values_thread) {
        const int cpu = sched_getcpu();
        math.decode_values_thread = std::make_unique<rknpu_cpu_worker>([cpu] {
            if (cpu >= 4 && cpu <= 7) {
                cpu_set_t mask;
                CPU_ZERO(&mask);
                CPU_SET(4 + (cpu - 4 + 1) % 4, &mask);
                pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
            }
        });
    }
    constexpr int row_width = kv_heads * head_width;
    const auto * key_source = static_cast<const ggml_fp16_t *>(k->data);
    const size_t key_stride = k->nb[1] / sizeof(*key_source);
    const size_t prefix = cache.keys.source.size();
    const bool verify = overlap &&
            prefix >= 1024 * row_width &&
            prefix <= size_t(live) * row_width && cache.keys.decode_width == keys;
    bool prefix_matches = true;
    if (verify && !math.decode_keys_thread) {
        const int cpu = sched_getcpu();
        math.decode_keys_thread = std::make_unique<rknpu_cpu_worker>([cpu] {
            if (cpu >= 4 && cpu <= 7) {
                cpu_set_t mask;
                CPU_ZERO(&mask);
                CPU_SET(4 + (cpu - 4 + 2) % 4, &mask);
                pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
            }
        });
    }
    if (verify) {
        math.decode_keys_thread->submit([&] {
            if (key_stride == row_width) {
                prefix_matches = std::memcmp(key_source, cache.keys.source.data(), prefix * sizeof(*key_source)) == 0;
                return;
            }
            for (size_t row = 0; row < prefix / row_width; ++row) {
                if (std::memcmp(key_source + row * key_stride, cache.keys.source.data() + row * row_width,
                            row_width * sizeof(*key_source)) != 0) {
                    prefix_matches = false;
                    return;
                }
            }
        });
    }
    const auto finish_keys = [&](bool success) {
        if (!verify) return success;
        math.decode_keys_thread->wait();
        if (!success || !prefix_matches) {
            cache.keys.source.clear();
            cache.keys.decode_width = 0;
            return false;
        }
        try {
            cache.keys.source.resize(size_t(live) * row_width);
        } catch (...) {
            cache.keys.source.clear();
            cache.keys.decode_width = 0;
            throw;
        }
        if (key_stride == row_width) {
            std::copy(key_source + prefix, key_source + cache.keys.source.size(), cache.keys.source.data() + prefix);
        } else {
            for (size_t row = prefix / row_width; row < size_t(live); ++row) {
                std::copy_n(key_source + row * key_stride, row_width, cache.keys.source.data() + row * row_width);
            }
        }
        return true;
    };
    try {
        math.decode_values_thread->submit([&] {
            try {
                values_ready = rknpu_flash_update_kv(v, cache.values, live, keys) &&
                        rknpu_flash_decode_weights(math, cache.values, keys, live, true);
            } catch (const std::bad_alloc &) {
                values_ready = false;
            }
            if (!values_ready) cache.values.decode_width = 0;
            cache.values.value_width = 0;
        });
    } catch (...) {
        finish_keys(false);
        throw;
    }

    const auto compute_probabilities = [&] {
        if (!rknpu_flash_update_kv(k, cache.keys, live, keys, 0, verify) ||
                !rknpu_flash_decode_weights(math, cache.keys, keys, live, false)) {
            cache.keys.decode_width = 0;
            return false;
        }
        std::array<int8_t, query_heads * head_width> queries;
        std::array<double, query_heads> scales;
        if (!rknpu_flash_quantize_query(q, 0, scale, cache.keys.scales, {queries.data(), queries.data() + group_heads * head_width}, scales)) return false;
        if (std::none_of(mask, mask + live, [](uint16_t value) { return (value & 0x7fff) != 0; }) &&
                rknpu_flash_decode_lut_prepare(math)) {
            const auto & codes = math.decode_exp_codes;
            const bool skip_zero = math.decode_exp_zero_tail;
            if (rknpu_flash_matmul_resident_output(math, head_width, keys, queries.data(), cache.keys, false,
                    [&](const int8_t * data, size_t stride) {
                const rknpu_buffer_range upload{0, probabilities.size()};
                auto * packed = static_cast<int8_t *>(math.gemm.ptr);
                const auto compute = [&](int group) {
                    const int offset = group * group_heads;
                    return rknpu_flash_decode_lut_cube(reinterpret_cast<const int32_t *>(data + group * stride),
                            live, keys, scales.data() + offset, codes.data(), skip_zero,
                            packed + offset * keys, denominators.data() + offset);
                };
                math.decode_values_thread->wait();
                bool other = false;
                math.decode_values_thread->submit([&] { other = compute(1); });
                const bool primary = compute(0);
                math.decode_values_thread->wait();
                return rknpu_buffer_end_cpu_ranges(math.fd, &math.gemm, &upload, 1) == 0 && primary && other;
            }, probabilities.size())) {
                packed_probabilities = true;
                return true;
            }
        }
        auto & dot = math.attention_dot;
        dot.resize(size_t(keys) * query_heads);
        if (!rknpu_flash_matmul_resident(math, head_width, keys, queries.data(), cache.keys, dot.data()) &&
                !rknpu_flash_matmul_pair<int8_t>(math, group_heads, head_width, keys, queries.data(), nullptr, dot.data(),
                    queries.data() + group_heads * head_width, nullptr, dot.data() + group_heads * keys,
                    false, &cache.keys.decode_weights)) return false;

        if (rknpu_flash_decode_lut_prepare(math)) {
            const auto compute = [&](int first, int last) {
                return rknpu_flash_decode_lut(math.decode_exp_codes, dot.data(), mask, live, keys, scales,
                        probabilities.data(), first, last);
            };
            math.decode_values_thread->wait();
            bool other = false;
            math.decode_values_thread->submit([&] { other = compute(group_heads, query_heads); });
            const bool primary = compute(0, group_heads);
            math.decode_values_thread->wait();
            if (primary && other) return true;
        }
        return rknpu_flash_decode_weights_i32(math, dot.data(), mask, live, keys, scales, probabilities.data());
    };
    const auto compute_output = [&] {
        const bool probabilities_ready = compute_probabilities();
        math.decode_values_thread->wait();
        if (!probabilities_ready || !values_ready) return false;

        std::array<int32_t, query_heads * head_width> combined;
        constexpr int band = group_heads * head_width;
        if (!rknpu_flash_matmul_resident(math, keys, head_width,
                    packed_probabilities ? nullptr : probabilities.data(), cache.values,
                    combined.data(), packed_probabilities)) {
            if (packed_probabilities) {
                constexpr int block = 16;
                // The resident PV path reads the input in place and writes beyond it.
                const auto * packed = static_cast<const int8_t *>(math.gemm.ptr);
                for (int group = 0; group < kv_heads; ++group) {
                    for (int k = 0; k < keys; k += block) {
                        for (int h = 0; h < group_heads; ++h) {
                            std::copy_n(packed + (group * keys + k) * group_heads + h * block, block,
                                    probabilities.data() + (group * group_heads + h) * keys + k);
                        }
                    }
                }
            }
            if (!rknpu_flash_matmul_pair<int8_t>(math, group_heads, keys, head_width,
                        probabilities.data(), nullptr, combined.data(),
                        probabilities.data() + group_heads * keys, nullptr, combined.data() + band, false, &cache.values.decode_weights)) {
                return false;
            }
        }
        if (!packed_probabilities) {
            for (int head = 0; head < query_heads; ++head) {
                const auto * row = probabilities.data() + head * keys;
                auto sum = vdupq_n_s32(0);
                for (int j = 0; j < keys; j += 16) {
                    sum = vpadalq_s16(sum, vpaddlq_s8(vld1q_s8(row + j)));
                }
                denominators[head] = vaddvq_s32(sum);
            }
        }
        return rknpu_flash_write_output(math, output, combined, denominators, cache.values.scales, 7, true);
    };
    bool computed;
    try {
        computed = compute_output();
    } catch (...) {
        math.decode_values_thread->wait();
        finish_keys(false);
        throw;
    }
    if (finish_keys(computed)) return true;
    return verify && !prefix_matches && rknpu_flash_decode_full(math, q, mask, k, v, live, keys, scale, output, cache, false);
}

static bool rknpu_flash_decode_four(rknpu_i32_math & math, const ggml_tensor * q, const ggml_tensor * k,
        const ggml_tensor * v, const uint16_t * mask, int live, int keys, double scale, float * output) {
    constexpr int heads_per_group = query_heads / 4;
    std::array<float, query_heads * head_width> queries, result;
    ggml_tensor query = *q;
    query.data = queries.data();
    query.nb[2] = head_width * sizeof(float);
    ggml_tensor key = *k, value = *v;
    key.ne[2] = value.ne[2] = kv_heads;
    for (int pair = 0; pair < 2; ++pair) {
        for (int group = 0; group < kv_heads; ++group) {
            const int original = pair * kv_heads + group;
            for (int h = 0; h < group_heads; ++h) {
                const auto * source = static_cast<const char *>(q->data) +
                        (original * heads_per_group + h % heads_per_group) * q->nb[2];
                std::memcpy(queries.data() + (group * group_heads + h) * head_width, source, head_width * sizeof(float));
            }
        }
        key.data = static_cast<char *>(k->data) + pair * kv_heads * k->nb[2];
        value.data = static_cast<char *>(v->data) + pair * kv_heads * v->nb[2];
        if (math.decode_kv.size() >= 64 && !math.decode_kv.count(key.data)) {
            auto entry = math.decode_kv.begin();
            math.free_kv_cache(entry->second);
            math.decode_kv.erase(entry);
        }
        if (!rknpu_flash_decode_full(math, &query, mask, &key, &value, live, keys, scale,
                    result.data(), math.decode_kv[key.data])) return false;
        for (int group = 0; group < kv_heads; ++group) {
            std::copy_n(result.data() + group * group_heads * head_width, heads_per_group * head_width,
                    output + (pair * kv_heads + group) * heads_per_group * head_width);
        }
    }
    return true;
}

template <int Groups = kv_heads>
static bool rknpu_flash_tiled_i8(rknpu_i32_math & math, const ggml_tensor * q, const uint16_t * masks,
        float * output, int keys, const std::vector<int> & live, int packed_keys, int tile_keys,
        int value_columns, bool short_chain, double attention_scale, unsigned fractional_bits,
        const std::array<std::vector<int8_t>, kv_heads> & packed_keys_by_head,
        const std::array<std::vector<int8_t>, kv_heads> & packed_values,
        const std::array<float, kv_heads> & key_scales, const std::array<float, kv_heads> & value_scales,
        int worker_index, int workers, int first_group = 0) {
    constexpr int heads = Groups * group_heads;
    const int queries = q->ne[1];
    const auto tile_width = [&](int base) { return std::min(tile_keys, packed_keys - base); };
    if (!math.ensure()) return false;
    std::array<std::array<int8_t, group_heads * head_width>, kv_heads> query_codes;
    std::array<double, query_heads> score_scales;
    std::array<int32_t, heads * cache_tile> dot;
    std::array<int8_t, heads * 2 * cache_tile> weights;
    std::array<int32_t, heads * 2 * (head_width + denominator_columns)> partial;
    std::array<int32_t, heads * head_width> combined;
    std::array<int32_t, heads> denominators;
    std::vector<int32_t> scores;
    std::array<int32_t, heads * (head_width + denominator_columns)> totals;
    for (int token = worker_index; token < queries; token += workers) {
        auto * dest = output + (token * query_heads + first_group * group_heads) * head_width;
        if (live[token] == 0) {
            std::fill_n(dest, heads * head_width, 0.0f);
            continue;
        }
        const int active = std::min(packed_keys, (live[token] + tile_keys - 1) / tile_keys * tile_keys);
        // Two INT8 digits keep 14 probability bits while the weighted sum fits INT32.
        const bool wide_weights = live[token] <= 1024;
        const unsigned weight_max = wide_weights ? 16383 : 127;
        if (!rknpu_flash_quantize_query(q, token, attention_scale, key_scales,
                {query_codes[0].data(), query_codes[1].data()}, score_scales)) return false;
        if constexpr (Groups == kv_heads) {
            if (short_chain) {
                const auto qk_pv = live[token] <= 8 ? rknpu_flash_qk_pv_short<8> :
                        rknpu_flash_qk_pv_short<16>;
                if (!qk_pv(math, partial.data(), masks + token * keys, live[token], score_scales,
                        weight_max, query_codes, packed_keys_by_head, packed_values, value_columns)) return false;
                for (int head = 0; head < query_heads; ++head) {
                    const auto * row = partial.data() + head * value_columns;
                    std::copy_n(row, head_width, combined.data() + head * head_width);
                    denominators[head] = row[head_width];
                }
                if (!rknpu_flash_write_output(math, dest, combined, denominators, value_scales, fractional_bits)) return false;
                continue;
            }
        }
        scores.resize(active * heads);
        for (int base = 0; base < active; base += tile_keys) {
            const int width = tile_width(base);
            if constexpr (Groups == kv_heads) {
                if (!rknpu_flash_matmul_pair(math, group_heads, head_width, width,
                        query_codes[0].data(), packed_keys_by_head[0].data() + base * head_width, dot.data(),
                        query_codes[1].data(), packed_keys_by_head[1].data() + base * head_width,
                        dot.data() + group_heads * width)) return false;
            } else {
                if (!rknpu_flash_matmul_i8(math, group_heads, head_width, width, query_codes[first_group].data(),
                        packed_keys_by_head[first_group].data() + base * head_width, dot.data())) return false;
            }
            for (int group = 0; group < Groups; ++group) {
                const auto * group_dot = dot.data() + group * group_heads * width;
                for (int head = 0; head < group_heads; ++head) {
                    for (int j = 0; j < width; ++j) {
                        scores[(base + j) * heads + group * group_heads + head] = group_dot[head * width + j];
                    }
                }
            }
        }
        std::array<double, heads> gains;
        std::copy_n(score_scales.begin() + first_group * group_heads, heads, gains.begin());
        if (!rknpu_flash_weights(math, scores, masks + token * keys, live[token], gains, weight_max)) return false;
        for (int base = 0; base < active; base += tile_keys) {
            const int width = tile_width(base);
            for (int group = 0; group < Groups; ++group) {
                auto * group_weights = weights.data() + group * 2 * group_heads * cache_tile;
                for (int head = 0; head < group_heads; ++head) {
                    for (int j = 0; j < width; ++j) {
                        group_weights[head * width + j] =
                                scores[(base + j) * heads + group * group_heads + head] & 127;
                    }
                }
                if (wide_weights) {
                    for (int head = 0; head < group_heads; ++head) {
                        for (int j = 0; j < width; ++j) {
                            group_weights[(group_heads + head) * width + j] =
                                    scores[(base + j) * heads + group * group_heads + head] >> 7;
                        }
                    }
                }
            }
            const int rows = wide_weights ? 2 * group_heads : group_heads;
            const int count = group_heads * value_columns;
            if constexpr (Groups == kv_heads) {
                if (!rknpu_flash_matmul_pair(math, rows, width, value_columns,
                        weights.data(), packed_values[0].data() + base * value_columns, partial.data(),
                        weights.data() + 2 * group_heads * cache_tile, packed_values[1].data() + base * value_columns,
                        partial.data() + rows * value_columns)) return false;
                if (wide_weights && !rknpu_flash_combine_pv(math, partial.data(), count)) return false;
            } else {
                if (wide_weights || !rknpu_flash_matmul_i8(math, rows, width, value_columns, weights.data(),
                        packed_values[first_group].data() + base * value_columns, partial.data())) return false;
            }
            if (base == 0) {
                std::copy_n(partial.data(), totals.size(), totals.data());
            } else {
                math.set_layout(totals.size());
                if (!math.upload({{0, int(totals.size()), totals.data()}, {1, int(totals.size()), partial.data()}}) ||
                        !math.run(2, 0, 1, totals.size(), rknpu_i32_op::add) ||
                        !math.read(2, totals.data(), totals.size())) return false;
            }
        }
        for (int head = 0; head < heads; ++head) {
            const auto * row = totals.data() + head * value_columns;
            std::copy_n(row, head_width, combined.data() + head * head_width);
            denominators[head] = row[head_width];
        }
        if constexpr (Groups == kv_heads) {
            if (!rknpu_flash_write_output(math, dest, combined, denominators, value_scales, fractional_bits)) return false;
        } else {
            if (!rknpu_flash_normalize_i8(math, combined, denominators, fractional_bits)) return false;
            const float scale = std::ldexp(value_scales[first_group], -int(fractional_bits));
            for (int i = 0; i < heads * head_width; ++i) dest[i] = combined[i] * scale;
        }
    }
    return true;
}

template <typename Compute>
static bool rknpu_flash_run_workers(rknpu_i32_math & math, int workers, const Compute & compute) {
    if (workers == 1 || std::getenv("RKNPU_CORE_MASK")) {
        return compute(math, 0, 1);
    }
    for (int i = 0; i < workers - 1; ++i) {
        auto & worker = math.prefill_workers[i];
        if (!worker) {
            const int fd = rknpu_device_open();
            if (fd < 0) return compute(math, 0, 1);
            worker = std::make_unique<rknpu_i32_math>(fd);
        }
    }
    const int cpu = sched_getcpu();
    const auto pin = [cpu](int index) {
        if (cpu >= 4 && cpu <= 7) {
            cpu_set_t mask;
            CPU_ZERO(&mask);
            CPU_SET(4 + (cpu - 4 + index + 1) % 4, &mask);
            pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
        }
    };
    auto & threads = math.prefill_threads;
    std::array<bool, 2> result{};
    for (int i = 0; i < workers - 1; ++i) {
        if (!threads[i]) {
            threads[i] = std::make_unique<rknpu_cpu_worker>([pin, i] { pin(i); });
        }
    }
    for (int i = 0; i < workers - 1; ++i) {
        threads[i]->submit([&, i] {
            result[i] = compute(*math.prefill_workers[i], i, workers);
        });
    }
    const bool complete = compute(math, workers - 1, workers);
    for (int i = 0; i < workers - 1; ++i) {
        threads[i]->wait();
    }
    return complete && result[0] && (workers == 2 || result[1]);
}

bool rknpu_flash_attn_i8(rknpu_i32_math & math, ggml_tensor * node) {
    const auto * q = node->src[0];
    const auto * k = node->src[1];
    const auto * v = node->src[2];
    const auto * mask = node->src[3];
    const int keys = k->ne[1], queries = q->ne[1];
    const double attention_scale = ggml_get_op_params_f32(node, 0);
    const unsigned fractional_bits = v->type == GGML_TYPE_I8 ? 0 : 7;
    const auto * masks = static_cast<const uint16_t *>(mask->data);
    auto * output = static_cast<float *>(node->data);
    std::vector<int> live(queries, 0);
    int max_live = 0;
    for (int token = 0; token < queries; ++token) {
        for (int j = 0; j < keys; ++j) {
            const uint16_t mask_value = masks[token * keys + j];
            if (mask_value == 0xfc00) continue;
            if ((mask_value & 0x7c00) == 0x7c00) return false;
            live[token] = j + 1;
        }
        max_live = std::max(max_live, live[token]);
    }
    if (max_live == 0) {
        std::fill_n(output, size_t(queries) * query_heads * head_width, 0.0f);
        return true;
    }
    if (k->ne[2] == 4) {
        const int decode_keys = keys == decode_slots && max_live > keys - 256 ? keys :
                std::max(decode_min_keys, GGML_PAD(max_live, 32));
        return math.ensure() && rknpu_flash_decode_four(math, q, k, v, masks, max_live, decode_keys,
                attention_scale, output);
    }
    const int packed_keys = (max_live + 31) / 32 * 32;
    const int tile_keys = std::min(cache_tile, packed_keys);
    const auto tile_width = [&](int base) { return std::min(tile_keys, packed_keys - base); };
    const int value_columns = head_width + denominator_columns;
    const int short_limit = queries == 1 ? 16 : rknpu_i32_math::qk_chain_keys;
    const bool short_chain = max_live <= short_limit && rknpu_chain_enabled();
    const bool batched = !short_chain && max_live <= prefill_keys && rknpu_chain_enabled();
    const bool direct_values = queries == 1 && batched;
    if (!math.ensure()) return false;
    const auto contiguous_kv = [](const ggml_tensor * tensor) {
        return tensor->type == GGML_TYPE_F16 && tensor->nb[1] == kv_heads * head_width * sizeof(ggml_fp16_t) &&
               tensor->nb[2] == head_width * sizeof(ggml_fp16_t);
    };
    // The resident QK split needs at least three 32-column blocks.
    if (queries == 1 && packed_keys >= decode_min_keys && packed_keys <= decode_slots && rknpu_chain_enabled() &&
            contiguous_kv(k) && contiguous_kv(v) && (math.decode_kv.size() < 64 || math.decode_kv.count(k->data))) {
        // Match the final prefill batch. Otherwise an extra pack is needed every 32 tokens.
        const int decode_keys = keys == decode_slots && max_live > keys - 256 ? keys : packed_keys;
        if (rknpu_flash_decode_full(math, q, masks, k, v, max_live, decode_keys, attention_scale,
                output, math.decode_kv[k->data])) return true;
    }
    if (direct_values && contiguous_kv(k) && contiguous_kv(v) && math.decode_kv.size() < 64) {
        auto & cache = math.decode_kv[k->data];
        auto & keys_i8 = cache.keys;
        auto & values_i8 = cache.values;
        keys_i8.decode_width = values_i8.decode_width = 0;
        if (!rknpu_flash_update_kv(k, keys_i8, max_live, packed_keys) ||
                !rknpu_flash_update_kv(v, values_i8, max_live, packed_keys, value_columns)) return false;
        const auto * resident = packed_keys >= 128 ? rknpu_flash_resident_values(math.fd, values_i8,
                max_live, packed_keys, value_columns) : nullptr;
        if (!resident) values_i8.value_width = 0;
        return rknpu_flash_prefill_i8(math, q, mask, output, live, attention_scale, fractional_bits, packed_keys,
                value_columns, keys_i8.codes, values_i8.codes, keys_i8.scales, values_i8.scales, 0, 1,
                &values_i8.packed_values, resident);
    }
    const bool warm_decode = queries > 1 && keys == decode_slots && max_live > keys - 256 &&
            contiguous_kv(k) && contiguous_kv(v) &&
            rknpu_chain_enabled() && (math.decode_kv.size() < 64 || math.decode_kv.count(k->data));
    const bool long_prefill = queries >= 32 && max_live >= 256 && keys <= decode_slots &&
            contiguous_kv(k) && contiguous_kv(v) && rknpu_chain_enabled();
    std::array<std::vector<int8_t>, kv_heads> packed_keys_by_head, packed_values, decoded_values;
    std::array<float, kv_heads> key_scales, value_scales;
    const size_t kv_size = size_t(packed_keys) * head_width;
    for (int group = 0; group < kv_heads; ++group) {
        auto & key_codes = packed_keys_by_head[group];
        auto & value_codes = decoded_values[group];
        key_codes.resize(kv_size);
        value_codes.resize(kv_size);
        if (!rknpu_flash_i8_codes(k, group, 0, max_live, key_codes.data(), key_scales[group]) ||
                !rknpu_flash_i8_codes(v, group, 0, max_live, value_codes.data(), value_scales[group])) return false;
    }
    const auto compute_long = [&](rknpu_i32_math & worker, int index, int workers) {
        return rknpu_flash_prefill_long(worker, q, mask, output, live, attention_scale, packed_keys,
                packed_keys_by_head, decoded_values, key_scales, value_scales, index, workers);
    };
    const bool computed_long = long_prefill && rknpu_flash_run_workers(math, 3, compute_long);
    if (computed_long && !warm_decode) return true;
    if (!computed_long) {
        for (int group = 0; group < kv_heads; ++group) {
            auto & transposed = packed_values[group];
            const auto & value_codes = decoded_values[group];
            if (direct_values) {
                transposed = std::move(decoded_values[group]);
                continue;
            }
            transposed.resize(size_t(packed_keys) * value_columns);
            for (int base = 0; base < packed_keys; base += tile_keys) {
                const int width = tile_width(base);
                for (int d = 0; d < head_width; ++d) {
                    for (int j = 0; j < width; ++j) {
                        transposed[base * value_columns + d * width + j] = value_codes[(base + j) * head_width + d];
                    }
                }
                // The extra GEMM column computes the sum of the same weights used for PV.
                std::fill_n(transposed.data() + base * value_columns + head_width * width, width, 1);
            }
        }
    }
    if (!computed_long && batched) {
        const auto compute = [&](rknpu_i32_math & worker, int index, int workers) {
            return rknpu_flash_prefill_i8(worker, q, mask, output, live, attention_scale, fractional_bits,
                    packed_keys, value_columns, packed_keys_by_head, packed_values, key_scales, value_scales, index, workers);
        };
        return rknpu_flash_run_workers(math, queries >= 4 * prefill_batch ? 3 : 1, compute);
    }
    if (max_live > cache_tile && queries == 1 && rknpu_chain_enabled() && !std::getenv("RKNPU_CORE_MASK")) {
        const auto compute = [&](rknpu_i32_math & worker, int index, int workers) {
            if (workers == 1) return rknpu_flash_tiled_i8(worker, q, masks, output, keys, live, packed_keys, tile_keys,
                    value_columns, false, attention_scale, fractional_bits, packed_keys_by_head, packed_values,
                    key_scales, value_scales, 0, 1);
            return rknpu_flash_tiled_i8<1>(worker, q, masks, output, keys, live, packed_keys, tile_keys, value_columns,
                    false, attention_scale, fractional_bits, packed_keys_by_head, packed_values, key_scales, value_scales,
                    0, 1, index);
        };
        return rknpu_flash_run_workers(math, 2, compute);
    }
    const auto compute = [&](rknpu_i32_math & worker, int index, int workers) {
        return rknpu_flash_tiled_i8(worker, q, masks, output, keys, live, packed_keys, tile_keys,
                value_columns, short_chain, attention_scale, fractional_bits, packed_keys_by_head,
                packed_values, key_scales, value_scales, index, workers);
    };
    const bool computed = computed_long ||
            rknpu_flash_run_workers(math, max_live > cache_tile && queries >= 3 &&
                    rknpu_chain_enabled() ? 3 : 1, compute);
    if (computed && warm_decode) {
        auto & cache = math.decode_kv[k->data];
        const auto prepare = [&](const ggml_tensor * tensor, rknpu_i32_math::kv_codes & state,
                std::array<std::vector<int8_t>, kv_heads> & codes, const std::array<float, kv_heads> & scales,
                bool values) {
            const auto * source = static_cast<const ggml_fp16_t *>(tensor->data);
            state.source.reserve(size_t(keys) * kv_heads * head_width);
            state.source.assign(source, source + size_t(max_live) * kv_heads * head_width);
            state.codes = std::move(codes);
            for (auto & group : state.codes) group.resize(size_t(keys) * head_width);
            state.scales = scales;
            state.updated_from.fill(0);
            state.value_width = 0;
            if (!rknpu_flash_decode_weights(math, state, keys, max_live, values)) {
                state.decode_width = 0;
            }
        };
        prepare(k, cache.keys, packed_keys_by_head, key_scales, false);
        prepare(v, cache.values, decoded_values, value_scales, true);
    }
    return computed;
}
