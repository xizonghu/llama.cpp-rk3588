#pragma once

#include "int32_ew.h"
#include "rknpu-worker.h"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <memory>
#include <unordered_map>
#include <vector>

struct rknpu_i32_math {
    using op = rknpu_i32_op;
    static constexpr int block_size_log2 = 14;
    static constexpr int block_size = 1 << block_size_log2;
    static constexpr int buffer_count = 12;
    static constexpr int qk_chain_keys = 8;
    static constexpr int pv_input_buffer = 8;
    static constexpr int short_exponent_levels = block_size_log2 - 4;
    static constexpr int short_exponent_columns = 1 << short_exponent_levels;
    int fd;
    rknpu_buffer_object commands = {};
    rknpu_buffer_object data = {};
    rknpu_buffer_object gemm = {};
    rknpu_buffer_object prefill_pv = {};
    rknpu_buffer_object prefill_keys = {};
    rknpu_buffer_object prefill_values_packed = {};
    rknpu_f16_exp_batch * decode_exp = nullptr;
    std::vector<int8_t> decode_exp_codes;
    bool decode_exp_zero_tail = false;
    std::vector<int32_t> decode_reciprocals;
    std::unique_ptr<rknpu_cpu_worker> decode_values_thread;
    std::unique_ptr<rknpu_cpu_worker> decode_keys_thread;

    explicit rknpu_i32_math(int device_fd) : fd(device_fd) {}

    ~rknpu_i32_math() {
        decode_values_thread.reset();
        decode_keys_thread.reset();
        for (auto & thread : prefill_threads) {
            thread.reset();
        }
        for (auto & entry : decode_kv) {
            rknpu_buffer_free(fd, &entry.second.keys.decode_program);
            rknpu_buffer_free(fd, &entry.second.values.decode_program);
            rknpu_buffer_free(fd, &entry.second.values.value_weights);
            rknpu_buffer_free(fd, &entry.second.keys.decode_weights);
            rknpu_buffer_free(fd, &entry.second.values.decode_weights);
        }
        rknpu_f16_exp_batch_free(decode_exp);
        rknpu_buffer_free(fd, &prefill_values_packed);
        rknpu_buffer_free(fd, &prefill_keys);
        rknpu_buffer_free(fd, &prefill_pv);
        rknpu_buffer_free(fd, &gemm);
        rknpu_buffer_free(fd, &data);
        rknpu_buffer_free(fd, &commands);
        for (auto & worker : prefill_workers) {
            if (worker) {
                const int worker_fd = worker->fd;
                worker.reset();
                rknpu_device_close(worker_fd);
            }
        }
    }

    std::array<std::unique_ptr<rknpu_i32_math>, 2> prefill_workers;
    std::array<std::unique_ptr<rknpu_cpu_worker>, 2> prefill_threads;
    std::vector<int32_t> attention_dot, prefill_partial;
    std::vector<int8_t> decode_probabilities;
    std::array<std::vector<int16_t>, 2> prefill_probabilities, prefill_values;
    struct kv_codes {
        std::vector<ggml_fp16_t> source;
        const void * stamped_source = nullptr;
        uint64_t generation = 0;
        std::array<std::vector<int8_t>, 2> codes;
        std::array<std::vector<int16_t>, 2> packed_values;
        std::array<float, 2> scales{};
        rknpu_buffer_object value_weights{};
        rknpu_buffer_object decode_weights{};
        rknpu_buffer_object decode_program{};
        std::array<rknpu_task, 4> decode_tasks;
        uint64_t decode_gemm_address = 0;
        uint64_t decode_weight_address = 0;
        size_t decode_output_offset = 0;
        int decode_program_width = 0;
        int decode_width = 0;
        int value_width = 0;
        std::array<int, 2> updated_from{};
    };
    struct kv_cache {
        kv_codes keys;
        kv_codes values;
    };
    std::unordered_map<const void *, kv_cache> decode_kv;

    static int padded(int count) { return (count + 3) / 4 * 4; }

    bool ensure(int elements = block_size) {
        return rknpu_buffer_ensure(fd, &data, buffer_count * elements * sizeof(int32_t) + RKNPU_DMA_PADDING) >= 0;
    }

    // Set the layout before a phase whose inputs are all written by the host.
    void set_layout(int count, int first_count = 0) {
        constexpr int cache_line_elements = 64 / sizeof(int32_t);
        buffer_elements = GGML_PAD(count, cache_line_elements);
        first_padding = GGML_PAD(std::max(0, first_count - buffer_elements), cache_line_elements);
    }

    struct source {
        int index;
        int count;
        const int32_t * values = nullptr;
        int32_t fill = 0;
    };

    bool upload(std::initializer_list<source> sources, bool overwrite = false) {
        size_t start = data.size, end = 0;
        for (const auto & input : sources) {
            const size_t offset = offset_bytes(input.index);
            start = std::min(start, offset);
            end = std::max(end, offset + padded(input.count) * sizeof(int32_t));
        }
        const rknpu_buffer_range range{start, end - start};
        if ((!overwrite || !rknpu_submit_parallel_supported()) &&
                rknpu_buffer_begin_cpu_ranges(fd, &data, &range, 1, 0)) return false;
        for (const auto & input : sources) {
            auto * dest = static_cast<int32_t *>(data.ptr) + offset_bytes(input.index) / sizeof(int32_t);
            if (input.values) {
                std::copy_n(input.values, input.count, dest);
                std::fill(dest + input.count, dest + padded(input.count), 0);
            } else {
                std::fill_n(dest, padded(input.count), input.fill);
            }
        }
        return rknpu_buffer_end_cpu_ranges(fd, &data, &range, 1) == 0;
    }

    bool read(int index, int32_t * output, int count) {
        const rknpu_buffer_range range{offset_bytes(index), count * sizeof(int32_t)};
        if (rknpu_buffer_begin_cpu_ranges(fd, &data, &range, 1, 2000000000LL)) return false;
        std::copy_n(static_cast<const int32_t *>(data.ptr) + range.offset / sizeof(int32_t), count, output);
        return rknpu_buffer_end_cpu_ranges(fd, &data, &range, 1) == 0;
    }

    bool run(int out, int a, int b, int count, op kind, unsigned scale = 1, unsigned shift = 0) {
        return run_scaled_rows(out, a, b, count, kind, std::array{rknpu_i32_scale{scale, shift}});
    }

    template <size_t Rows>
    bool run_scaled_rows(int out, int a, int b, int columns, op kind, const std::array<rknpu_i32_scale, Rows> & scales) {
        return rknpu_i32_ew(fd, commands, data.handle, address(out), address(a), address(b), padded(columns), kind, scales);
    }

    struct step {
        int out, a, b;
        op kind;
        unsigned multiplier = 1;
        unsigned shift = 0;
        int elements = 0;
        int b_offset = 0;
        int a_offset = 0;
        int out_offset = 0;
        unsigned rows = 1;
        unsigned a_gap = 0, b_gap = 0, out_gap = 0;
        rknpu_output_type out_precision = RKNPU_OUTPUT_I32;
        int32_t cvt_offset = 0;
        unsigned cvt_shift = 0;
        unsigned relux_limit = 0;
        unsigned channel_groups = 0;
    };

    template <size_t Steps, size_t Programs = 0>
    bool run_chain(int count, const std::array<step, Steps> & sequence, size_t length,
            const std::array<uint64_t, 256> * prefix = nullptr, uint32_t prefix_words = 0,
            const std::array<uint64_t, 256> * suffix = nullptr, uint32_t suffix_words = 0) {
        if (!length || length > Steps || (Programs && (!prefix || !prefix_words || (suffix && !suffix_words)))) return false;
        constexpr uint32_t words = RKNPU_I32_PROGRAM_WORDS;
        const size_t stride = rknpu_chain_words(words);
        const size_t prefix_stride = rknpu_chain_words(prefix_words);
        const size_t offset = Programs * prefix_stride;
        const size_t suffix_offset = offset + length * stride;
        const size_t suffix_stride = rknpu_chain_words(suffix_words);
        if (rknpu_buffer_ensure(fd, &commands, (suffix_offset + Programs * suffix_stride) * sizeof(uint64_t)) < 0 ||
                rknpu_buffer_begin_cpu(fd, &commands, 1, 0)) {
            return false;
        }
        std::array<rknpu_task, Steps + 2 * Programs> tasks;
        for (size_t i = 0; i < Programs; ++i) {
            if (rknpu_chain_pack_at(&commands, &tasks[i], i * prefix_stride, (i + 1) * prefix_stride,
                    prefix[i].data(), prefix_words, i + 1 < Programs ? prefix_words : words)) {
                rknpu_buffer_end_cpu(fd, &commands);
                return false;
            }
        }
        for (size_t i = 0; i < length; ++i) {
            const auto & command = sequence[i];
            const int elements = padded(command.elements ? command.elements : count);
            const unsigned rows = command.rows == 1 && elements > block_size && elements % 8 == 0 &&
                    !command.a_gap && !command.b_gap && !command.out_gap && !command.channel_groups ? 2 : command.rows;
            rknpu_i32_program regs;
            const size_t at = offset + i * stride;
            if (!rknpu_i32_encode(regs, address(command.out) + command.out_offset * sizeof(int32_t),
                    address(command.a) + command.a_offset * sizeof(int32_t),
                    address(command.b) + command.b_offset * sizeof(int32_t),
                    elements, command.kind, {command.multiplier, command.shift},
                    rows, command.a_gap, command.b_gap, command.out_gap, command.out_precision,
                    command.cvt_offset, command.cvt_shift, command.relux_limit, command.channel_groups) ||
                rknpu_chain_pack_at(&commands, &tasks[Programs + i], at, i + 1 < length || suffix ? at + stride : at,
                    regs.data(), words, i + 1 == length && suffix ? suffix_words : words)) {
                rknpu_buffer_end_cpu(fd, &commands);
                return false;
            }
        }
        if (suffix) {
            for (size_t i = 0; i < Programs; ++i) {
                const size_t at = suffix_offset + i * suffix_stride;
                if (rknpu_chain_pack_at(&commands, &tasks[Programs + length + i],
                        at, i + 1 < Programs ? at + suffix_stride : at, suffix[i].data(), suffix_words, suffix_words)) {
                    rknpu_buffer_end_cpu(fd, &commands);
                    return false;
                }
            }
        }
        const size_t total = Programs + length + (suffix ? Programs : 0);
        const bool valid = rknpu_chain_verify(&commands, tasks.data(), total) == 0;
        if (rknpu_buffer_end_cpu(fd, &commands) || !valid) {
            return false;
        }
        return rknpu_submit_tasks(fd, tasks.data(), total, &commands.handle, 1, &data.handle, 1,
                RKNPU_SUBMIT_CHAINED) == 0;
    }

    template <size_t Steps>
    bool run_sequence(int count, const std::array<step, Steps> & sequence) {
        if (rknpu_chain_enabled()) {
            return run_chain(count, sequence, Steps);
        }
        for (const auto & command : sequence) {
            if (!run(command.out, command.a, command.b, count, command.kind, command.multiplier, command.shift)) {
                return false;
            }
        }
        return true;
    }

    // Rows are interleaved so each reduction step can process all rows at once.
    template <size_t Rows>
    bool reduce_rows(const std::vector<int32_t> & input, int columns, op kind, int32_t identity, std::array<int32_t, Rows> & result) {
        static_assert(Rows % 4 == 0 && block_size % Rows == 0 && Rows < block_size);
        if (columns > 2 && rknpu_chain_enabled()) {
            // Only the input spans two blocks. The first reduction command writes one block.
            constexpr int tile = 2 * block_size / Rows;
            if (columns > int(block_size / Rows) && !ensure(2 * block_size)) return false;
            const int32_t * values = input.data();
            std::vector<int32_t> partial;
            // Read back only one reduced column per tile.
            while (columns > tile) {
                const int blocks = (columns + tile - 1) / tile;
                std::vector<int32_t> next(blocks * Rows);
                for (int i = 0; i < blocks; ++i) {
                    if (!reduce_block(values + i * tile * Rows, std::min(tile, columns - i * tile),
                            kind, identity, next.data() + i * Rows, Rows)) return false;
                }
                partial = std::move(next);
                values = partial.data();
                columns = blocks;
            }
            return reduce_block(values, columns, kind, identity, result.data(), Rows);
        }

        std::vector<int32_t> work(input.begin(), input.begin() + columns * Rows);
        while (columns > 1) {
            columns = (columns + 1) / 2;
            const int half = columns * Rows;
            work.resize(half * 2, identity);
            for (int offset = 0; offset < half; offset += block_size) {
                const int count = std::min(block_size, half - offset);
                set_layout(count);
                if (!upload({{0, count, work.data() + offset}, {1, count, work.data() + half + offset}}) ||
                        !run(2, 0, 1, count, kind) || !read(2, work.data() + offset, count)) return false;
            }
            work.resize(half);
        }
        std::copy_n(work.begin(), Rows, result.begin());
        return true;
    }

    template <size_t Rows>
    bool exponentiate_rows(std::vector<int32_t> & scores, int columns, const std::array<int32_t, Rows> & maxima, unsigned weight_max) {
        static_assert(block_size % Rows == 0);
        const int size = columns * Rows;
        const int span = std::min(size, block_size);
        std::vector<int32_t> maximum(span);
        for (int i = 0; i < span; i += Rows) {
            std::copy(maxima.begin(), maxima.end(), maximum.begin() + i);
        }
        const auto exponent = exponent_steps(weight_max);
        for (int offset = 0; offset < size; offset += block_size) {
            const int count = std::min(size - offset, block_size);
            set_layout(count);
            if (!upload({{0, count, scores.data() + offset}, {1, count, maximum.data()}, {2, count},
                         {3, count, nullptr, -2048}, {4, count, nullptr, 32767}}) ||
                    !run_sequence(count, exponent) || !read(7, scores.data() + offset, count)) return false;
        }
        return true;
    }

    template <size_t Rows>
    bool exponentiate_short_rows(std::vector<int32_t> & scores, int columns, int32_t identity, unsigned weight_max) {
        static_assert(Rows % 4 == 0 && short_exponent_columns * Rows <= block_size);
        int extent = 1;
        while (extent < columns) extent *= 2;
        const int size = columns * Rows;
        const int elements = extent * Rows;
        std::array<int32_t, short_exponent_columns * Rows> values;
        std::copy_n(scores.data(), size, values.data());
        std::fill(values.data() + size, values.data() + elements, identity);

        std::array<step, 2 * short_exponent_levels + 12> sequence;
        size_t length = 0;
        int src = 0, scratch = 8;
        for (int half = elements / 2; half >= int(Rows); half /= 2) {
            const int dst = half == int(Rows) ? 1 : scratch;
            sequence[length++] = {dst, src, src, op::maximum, 1, 0, half, half};
            src = dst;
            scratch = scratch == 8 ? 9 : 8;
        }
        // Broadcast the per-head maxima into the interleaved score layout.
        for (int copied = Rows; copied < elements; copied *= 2) {
            sequence[length++] = {1, 1, 2, op::add, 1, 0, copied, 0, 0, copied};
        }
        const auto exponent = exponent_steps(weight_max);
        std::copy(exponent.begin(), exponent.end(), sequence.begin() + length);
        length += exponent.size();

        set_layout(elements);
        return upload({{0, elements, values.data()}, {2, elements},
                       {3, elements, nullptr, -2048}, {4, elements, nullptr, 32767}}) &&
               run_chain(elements, sequence, length) && read(7, scores.data(), size);
    }
    template <size_t Rows>
    bool exponentiate_batch(int32_t * scores, int extent, int batches, unsigned weight_max) {
        const int elements = extent * Rows * batches;
        std::array<step, 2 * short_exponent_levels + 13> sequence;
        size_t length = 0;
        set_layout(elements);
        return upload({{0, elements, scores}, {2, elements}, {3, elements, nullptr, -2048}}) &&
               exponentiate_batch<Rows>(scores, extent, batches, weight_max, 0, sequence, length);
    }

    template <size_t Rows, size_t Steps, size_t Programs = 0>
    bool exponentiate_batch(int32_t * scores, int extent, int batches, unsigned weight_max, int input,
            std::array<step, Steps> & sequence, size_t length,
            const std::array<uint64_t, 256> * prefix = nullptr, uint32_t prefix_words = 0) {
        const int elements = extent * Rows * batches;
        int src = input, scratch = 8;
        for (int width = extent, half = width / 2; half > 0; width = half, half /= 2) {
            const int dst = half == 1 ? 1 : scratch;
            sequence[length++] = {dst, src, src, op::maximum, 1, 0, int(half * Rows * batches), int(half * Rows),
                    0, 0, unsigned(batches), unsigned(half * Rows / 4), unsigned(half * Rows / 4),
                    half == 1 ? unsigned((extent - 1) * Rows / 4) : 0};
            src = dst;
            scratch = scratch == 8 ? 9 : 8;
        }
        if (extent == 1) sequence[length++] = {1, input, 2, op::add};
        for (int copied = 1; copied < extent; copied *= 2) {
            const unsigned gap = (extent - copied) * Rows / 4;
            sequence[length++] = {1, 1, 2, op::add, 1, 0, int(copied * Rows * batches), 0, 0, int(copied * Rows),
                    unsigned(batches), gap, gap, gap};
        }
        const auto exponent = exponent_steps<true>(weight_max, input);
        std::copy(exponent.begin(), exponent.end(), sequence.begin() + length);
        length += exponent.size();
        return run_chain<Steps, Programs>(elements, sequence, length, prefix, prefix_words) &&
               read(7, scores, elements);
    }

    template <unsigned Extent, size_t Rows, size_t Programs>
    bool qk_pv_short(int columns, const int32_t * mask,
            const std::array<rknpu_i32_scale, Rows> & scales, int32_t masked, unsigned weight_max,
            const std::array<std::array<uint64_t, 256>, Programs> & prefix, uint32_t prefix_words,
            const std::array<std::array<uint64_t, 256>, Programs> & suffix, uint32_t suffix_words) {
        static_assert(Rows % Programs == 0);
        constexpr unsigned lanes = 4, extent = Extent, group_rows = Rows / Programs;
        constexpr unsigned key_width = group_rows * lanes, group_size = key_width * extent;
        constexpr int elements = group_size * Programs;
        constexpr int raw = 0, maxima = 1, zero = 2, scaled = 11;
        const bool has_bias = columns != int(extent) || std::any_of(mask, mask + columns,
                [](int32_t b) { return b != 0; });
        std::array<int32_t, elements> values, valid;
        for (size_t group = 0; group < Programs; ++group) {
            for (size_t key = 0; key < extent; ++key) {
                const int32_t live = key < unsigned(columns) && mask[key] != masked ? 1 : 0;
                std::fill_n(valid.data() + group * group_size + key * key_width, key_width, live);
            }
        }
        if (has_bias) {
            for (size_t group = 0; group < Programs; ++group) {
                for (size_t key = 0; key < extent; ++key) {
                    const int32_t add = key < unsigned(columns) ? mask[key] : masked;
                    std::fill_n(values.data() + group * group_size + key * key_width, key_width, add);
                }
            }
        }
        constexpr size_t max_steps = Rows + 1 + 2 * short_exponent_levels + 12 + 1;
        std::array<step, max_steps> sequence;
        size_t length = 0;
        std::array<int32_t, elements> multipliers;
        for (size_t group = 0; group < Programs; ++group) {
            for (size_t first = 0; first < group_rows;) {
                const unsigned shift = scales[group * group_rows + first].shift;
                size_t end = first;
                do {
                    for (unsigned k = 0; k < extent; ++k) {
                        const auto multiplier = scales[group * group_rows + end].multiplier;
                        std::fill_n(multipliers.data() + group * group_size + k * key_width + end * lanes, lanes, multiplier);
                    }
                    ++end;
                } while (end < group_rows && scales[group * group_rows + end].shift == shift);
                const int offset = group * group_size + first * lanes;
                const unsigned gap = group_rows - (end - first);
                sequence[length++] = {scaled, raw, 4, op::multiply_shift, 1, shift,
                        int(extent * (end - first) * lanes), offset, offset, offset, extent, gap, gap, gap};
                first = end;
            }
        }
        if (has_bias) sequence[length++] = {raw, scaled, maxima, op::add};
        const int score_input = has_bias ? raw : scaled;
        // A strided DPU line covers one KV group at each reduction step.
        int src = score_input, scratch = 8;
        for (unsigned width = extent; width > 1; width /= 2) {
            const unsigned half = width / 2;
            const int dst = half == 1 ? maxima : scratch;
            sequence[length++] = {dst, src, src, op::maximum, 1, 0, int(half * Programs * key_width),
                    int(half * key_width), 0, 0, Programs, half * group_rows, half * group_rows,
                    half == 1 ? (extent - 1) * group_rows : 0};
            src = dst;
            scratch = scratch == 8 ? 9 : 8;
        }
        for (unsigned copied = 1; copied < extent; copied *= 2) {
            const unsigned gap = (extent - copied) * group_rows;
            sequence[length++] = {maxima, maxima, zero, op::add, 1, 0, int(copied * Programs * key_width),
                    0, 0, int(copied * key_width), Programs, gap, gap, gap};
        }
        const auto exponent = exponent_steps<true>(weight_max, score_input);
        std::copy(exponent.begin(), exponent.end(), sequence.begin() + length);
        length += exponent.size();

        // Clear masked scores and write the native INT16 PV input cube.
        sequence[length++] = {pv_input_buffer, 7, 10, op::multiply, 1, 0, elements, 0, 0, 0, 1, 0, 0, 0, RKNPU_OUTPUT_I16};
        const bool uploaded = has_bias ? upload({{maxima, elements, values.data()}, {zero, elements},
                        {3, elements, nullptr, -2048}, {4, elements, multipliers.data()}, {10, elements, valid.data()}}) :
                upload({{zero, elements}, {3, elements, nullptr, -2048}, {4, elements, nullptr, 32767},
                        {4, elements, multipliers.data()}, {10, elements, valid.data()}});
        return uploaded && run_chain<max_steps, Programs>(elements, sequence, length, prefix.data(), prefix_words,
                suffix.data(), suffix_words);
    }
private:
    bool reduce_block(const int32_t * values, int columns,
            op kind, int32_t identity, int32_t * result, int rows) {
        if (columns == 1) {
            std::copy_n(values, rows, result);
            return true;
        }
        int extent = 1;
        while (extent < columns) extent *= 2;
        const int elements = extent * rows;
        // Pad with the identity so each DMA result can feed the next pair of halves.
        std::array<int32_t, 2 * block_size> padded_values;
        std::copy_n(values, columns * rows, padded_values.data());
        std::fill(padded_values.data() + columns * rows, padded_values.data() + elements, identity);
        set_layout(elements);
        if (!upload({{0, elements, padded_values.data()}})) return false;

        std::array<step, block_size_log2> sequence;
        size_t length = 0;
        int src = 0, dst = 2;
        for (int half = elements / 2; half >= rows; half /= 2) {
            sequence[length++] = {dst, src, src, kind, 1, 0, half, half};
            std::swap(src, dst);
        }
        return run_chain(elements, sequence, length) && read(src, result, rows);
    }

    template <bool FuseConversions = false>
    static auto exponent_steps(unsigned weight_max, int scores = 0) {
        std::array<step, FuseConversions ? 10 : 12> sequence;
        sequence[0] = {5, scores, 1, op::subtract};
        sequence[1] = {6, 5, 3, op::maximum};
        int next = 2;
        int a = 6, b = 5;
        if constexpr (FuseConversions) {
            sequence[1].cvt_offset = 32767;
        } else {
            sequence[next++] = {5, 6, 4, op::add};
            std::swap(a, b);
        }
        // Squaring eight times approximates exp(x) by (1 + x/256)^256 in Q15.
        constexpr int squares = FuseConversions ? 7 : 8;
        for (int i = 0; i < squares; ++i) {
            sequence[next++] = {b, a, a, op::multiply, 1, 15};
            std::swap(a, b);
        }
        if constexpr (FuseConversions) {
            // Keep the rounding of the last square and the weight scaling as two shifts.
            sequence.back() = {7, a, a, op::multiply_shift, weight_max, 15};
            sequence.back().cvt_shift = 15;
        } else {
            sequence.back() = {7, a, 2, op::add, weight_max, 15};
        }
        return sequence;
    }

    int buffer_elements = block_size;
    int first_padding = 0;

    size_t offset_bytes(int index) const {
        return (index * buffer_elements + (index > 0 ? first_padding : 0)) * sizeof(int32_t);
    }

    uint32_t address(int index) const {
        return data.dma_address + offset_bytes(index);
    }
};
