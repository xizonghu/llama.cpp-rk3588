#include "rknpu-impl.h"

#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

static constexpr int rope_width = 128;
static constexpr int rope_positions = 131072;
static constexpr float rope_base = 5000000.0f;

static bool rknpu_rope_enabled() {
    const char * enabled = std::getenv("GGML_RKNPU_ROPE");
    return enabled && std::strcmp(enabled, "1") == 0;
}

static void rknpu_prepare_rope_fp16(rknpu_rope_tables & tables) {
    const float theta_scale = std::pow(rope_base, -2.0f / rope_width);
    tables.cosine.resize(rope_positions * rope_width);
    tables.sine.resize(tables.cosine.size());
    for (int position = 0; position < rope_positions; ++position) {
        float theta = position;
        auto * cos_row = tables.cosine.data() + position * rope_width;
        auto * sin_row = tables.sine.data() + position * rope_width;
        for (int channel = 0; channel < rope_width; channel += 2) {
            cos_row[channel] = cos_row[channel + 1] = static_cast<_Float16>(std::cos(theta));
            sin_row[channel] = static_cast<_Float16>(-std::sin(theta));
            sin_row[channel + 1] = static_cast<_Float16>(std::sin(theta));
            theta *= theta_scale;
        }
    }
}

bool rknpu_supports_rope(const ggml_tensor * op) {
    const auto * input = op->src[0];
    const auto * positions = op->src[1];
    return rknpu_rope_enabled() && !op->src[2] && input->type == GGML_TYPE_F32 && op->type == input->type &&
           positions->type == GGML_TYPE_I32 && ggml_is_contiguous(positions) &&
           ggml_is_contiguous(op) && input->nb[0] == ggml_type_size(input->type) && ggml_are_same_shape(input, op) &&
           op->ne[0] == rope_width && op->ne[1] > 0 && op->ne[1] <= 16 &&
           op->ne[2] > 0 && op->ne[2] <= 512 && op->ne[3] == 1 && ggml_nelements(positions) >= op->ne[2] &&
           ggml_get_op_params_i32(op, 1) == rope_width &&
           ggml_get_op_params_i32(op, 2) == GGML_ROPE_TYPE_NORMAL && ggml_get_op_params_i32(op, 15) == 0 &&
           ggml_get_op_params_f32(op, 5) == rope_base && ggml_get_op_params_f32(op, 6) == 1.0f &&
           ggml_get_op_params_f32(op, 7) == 0.0f && ggml_get_op_params_f32(op, 8) == 1.0f;
}

bool rknpu_supports_host_rope(const ggml_tensor * op) {
    const auto * input = op->src[0];
    const auto * positions = op->src[1];
    const auto * projection = input && input->op == GGML_OP_RESHAPE ? input->src[0] : nullptr;
    const auto * weight = projection && projection->op == GGML_OP_MUL_MAT ? projection->src[0] : nullptr;
    const int mode = ggml_get_op_params_i32(op, 2);
    return rknpu_w8a8_enabled() && !rknpu_fp16_matmul_enabled() && !std::getenv("GGML_RKNPU_TENSOR") &&
           weight && rknpu_kv_buffer(weight->buffer) && rknpu_attention_weight(weight) &&
           rknpu_supports_mul_mat(ggml_backend_buffer_get_type(weight->buffer), projection) &&
           positions && !op->src[2] && !op->view_src && input->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(input) && ggml_is_contiguous(op) && ggml_are_same_shape(input, op) &&
           op->ne[0] == rope_width && op->ne[3] == 1 &&
           positions->type == GGML_TYPE_I32 && ggml_is_contiguous(positions) && ggml_nelements(positions) >= op->ne[2] &&
           ggml_get_op_params_i32(op, 1) == rope_width && ggml_get_op_params_i32(op, 15) == 0 &&
           (mode == GGML_ROPE_TYPE_NORMAL || mode == GGML_ROPE_TYPE_NEOX) &&
           ggml_get_op_params_f32(op, 7) == 0.0f;
}

void rknpu_host_rope(ggml_tensor * op) {
    const auto * input = op->src[0];
    const auto * positions = static_cast<const int32_t *>(op->src[1]->data);
    const float theta_scale = std::pow(ggml_get_op_params_f32(op, 5), -2.0f / rope_width);
    const float freq_scale = ggml_get_op_params_f32(op, 6);
    const float attn_factor = ggml_get_op_params_f32(op, 8);
    const bool normal = ggml_get_op_params_i32(op, 2) == GGML_ROPE_TYPE_NORMAL;
    const int offset = normal ? 1 : rope_width / 2;
    std::array<float, rope_width / 2> cosines, sines;
    for (int64_t token = 0; token < op->ne[2]; ++token) {
        float theta = positions[token];
        for (int pair = 0; pair < rope_width / 2; ++pair) {
            cosines[pair] = std::cos(theta * freq_scale) * attn_factor;
            sines[pair] = std::sin(theta * freq_scale) * attn_factor;
            theta *= theta_scale;
        }
        for (int64_t head = 0; head < op->ne[1]; ++head) {
            const auto * src = static_cast<const float *>(input->data) + (token * op->ne[1] + head) * rope_width;
            auto * dst = static_cast<float *>(op->data) + (token * op->ne[1] + head) * rope_width;
            for (int pair = 0; pair < rope_width / 2; ++pair) {
                const int i = normal ? 2 * pair : pair;
                const float x = src[i], y = src[i + offset];
                dst[i] = x * cosines[pair] - y * sines[pair];
                dst[i + offset] = x * sines[pair] + y * cosines[pair];
            }
        }
    }
}

int rknpu_find_rope_pair(ggml_cgraph * graph, int first, ggml_tensor * const * projections, ggml_tensor * (&rotations)[2]) {
    const int n_nodes = ggml_graph_n_nodes(graph);
    int found = 0;
    for (int i = first; i < n_nodes; ++i) {
        auto * node = ggml_graph_node(graph, i);
        if (ggml_op_is_empty(node->op)) {
            continue;
        }
        const auto * input = node->src[0];
        if (node->op != GGML_OP_ROPE || !rknpu_supports_rope(node) || node->ne[2] != 1 ||
                input->op != GGML_OP_RESHAPE || input->src[0] != projections[found] ||
                !ggml_is_contiguous(input) || ggml_nelements(node) != ggml_nelements(projections[found])) {
            return -1;
        }
        rotations[found++] = node;
        if (found == 2) {
            return rotations[0]->src[1] == rotations[1]->src[1] ? i : -1;
        }
    }
    return -1;
}

bool rknpu_prepare_rope_pair(int fd, rknpu_rope_pair & pair, ggml_tensor * const * rotations) {
    const int position = *static_cast<const int32_t *>(rotations[0]->src[1]->data);
    if (position < 0 || position >= rope_positions) {
        return false;
    }
    const int heads = rotations[0]->ne[1] + rotations[1]->ne[1];
    const int rows = GGML_PAD(heads, 4);
    const size_t data_bytes = rows * rope_width * sizeof(_Float16);
    const size_t weights_bytes = rope_width * rope_width * sizeof(_Float16);
    const int weights_alloc = rknpu_buffer_ensure(fd, &pair.weights, weights_bytes + RKNPU_DMA_PADDING);
    if (weights_alloc != 0) {
        pair.position = -1;
    }
    if (weights_alloc < 0 || rknpu_buffer_ensure(fd, &pair.input, data_bytes + RKNPU_DMA_PADDING) < 0 ||
            rknpu_buffer_ensure(fd, &pair.output, data_bytes + RKNPU_DMA_PADDING) < 0 ||
            rknpu_buffer_ensure(fd, &pair.commands, 256 * sizeof(uint64_t)) < 0) {
        return false;
    }
    if (pair.position != position) {
        if (rknpu_buffer_begin_cpu(fd, &pair.weights, 1, 0)) {
            return false;
        }
        if (pair.position < 0) {
            std::memset(pair.weights.ptr, 0, pair.weights.size);
        }
        auto * weights = static_cast<_Float16 *>(pair.weights.ptr);
        const float theta_scale = std::pow(rope_base, -2.0f / rope_width);
        float theta = position;
        for (int c = 1; c <= rope_width; c += 2) {
            const _Float16 cosine = std::cos(theta);
            const _Float16 sine = std::sin(theta);
            weights[rknpu_weight_offset_f16(rope_width, c, c)] = cosine;
            weights[rknpu_weight_offset_f16(rope_width, c + 1, c + 1)] = cosine;
            weights[rknpu_weight_offset_f16(rope_width, c, c + 1)] = -sine;
            weights[rknpu_weight_offset_f16(rope_width, c + 1, c)] = sine;
            theta *= theta_scale;
        }
        pair.position = -1;
        if (rknpu_buffer_end_cpu(fd, &pair.weights)) {
            return false;
        }
        pair.position = position;
    }
    if (rknpu_buffer_begin_cpu(fd, &pair.input, 1, 0)) {
        return false;
    }
    std::fill_n(static_cast<_Float16 *>(pair.input.ptr) + heads * rope_width, (rows - heads) * rope_width, 0);
    return true;
}

bool rknpu_compute_rope_pair(int fd, rknpu_rope_pair & pair, ggml_tensor * const * rotations) {
    const int heads = rotations[0]->ne[1] + rotations[1]->ne[1];
    std::array<uint64_t, 256> regs;
    rknpu_matmul_program params{};
    params.m = GGML_PAD(heads, 4);
    params.k = params.n = rope_width;
    params.input = { pair.input.dma_address, RKNPU_TYPE_F16, RKNPU_LAYOUT_ROW_MAJOR, rope_width * sizeof(_Float16) };
    params.weights = { pair.weights.dma_address, RKNPU_TYPE_F16, RKNPU_LAYOUT_PACKED_WEIGHTS, 0 };
    params.output = { pair.output.dma_address, RKNPU_TYPE_F16, RKNPU_LAYOUT_ROW_MAJOR, rope_width * sizeof(_Float16) };
    params.commands = { regs.data(), regs.size(), 0 };
    if (rknpu_encode_matmul(&params) ||
            rknpu_buffer_end_cpu(fd, &pair.input) || rknpu_buffer_begin_cpu(fd, &pair.commands, 1, 0)) {
        return false;
    }
    std::copy_n(regs.data(), params.commands.word_count, static_cast<uint64_t *>(pair.commands.ptr));
    if (rknpu_buffer_end_cpu(fd, &pair.commands)) {
        return false;
    }
    const uint32_t inputs[] = { pair.input.handle, pair.weights.handle, pair.commands.handle };
    const uint32_t outputs[] = { pair.output.handle };
    constexpr uint64_t wait_ns = 2000000000;
    if (rknpu_submit_program(fd, &pair.commands, params.commands.word_count, inputs, 3, outputs, 1, wait_ns / 1000000) ||
            rknpu_buffer_begin_cpu(fd, &pair.output, 0, wait_ns)) {
        return false;
    }
    const auto * output = static_cast<const _Float16 *>(pair.output.ptr);
    for (int i = 0; i < 2; ++i) {
        const size_t elements = ggml_nelements(rotations[i]);
        std::copy_n(output, elements, static_cast<float *>(rotations[i]->data));
        output += elements;
    }
    return true;
}

static bool rknpu_rope_batch(int fd, rknpu_rope_tables & tables, ggml_tensor * op) {
    constexpr int width = 32, lanes = 8;
    constexpr int tile_rows = 255;
    constexpr size_t weights_bytes = width * width * sizeof(_Float16);
    constexpr size_t inputs_offset = weights_bytes + RKNPU_DMA_PADDING;
    constexpr size_t slot_bytes = tile_rows * rope_width * sizeof(_Float16) + RKNPU_DMA_PADDING;
    auto & data = tables.data;
    const int alloc = rknpu_buffer_ensure(fd, &data, inputs_offset + 7 * slot_bytes);
    if (alloc < 0 || rknpu_buffer_ensure(fd, &tables.commands, 3 * 256 * sizeof(uint64_t)) < 0) return false;
    if (alloc > 0) {
        const rknpu_buffer_range range{0, weights_bytes};
        if (rknpu_buffer_begin_cpu_ranges(fd, &data, &range, 1, 0)) return false;
        auto * weights = static_cast<_Float16 *>(data.ptr);
        std::fill_n(weights, width * width, 0);
        for (int c = 1; c <= width; ++c) weights[rknpu_weight_offset_f16(width, c, c)] = 1;
        if (rknpu_buffer_end_cpu_ranges(fd, &data, &range, 1)) return false;
    }

    const auto * input = op->src[0];
    const auto * positions = static_cast<const int32_t *>(op->src[1]->data);
    auto * output = static_cast<float *>(op->data);
    const int heads = op->ne[1], tokens = op->ne[2];
    const auto address = [&](int slot) { return inputs_offset + slot * slot_bytes; };
    const auto values = [&](int slot) { return reinterpret_cast<_Float16 *>(static_cast<char *>(data.ptr) + address(slot)); };
    for (int start = 0; start < heads * tokens; start += tile_rows) {
        const int count = std::min(tile_rows, heads * tokens - start);
        const int rows = std::max(12, count * rope_width / width);
        const int elements = rows * width;
        const rknpu_buffer_range range{address(0), 3 * slot_bytes + elements * sizeof(_Float16)};
        if (rknpu_buffer_begin_cpu_ranges(fd, &data, &range, 1, 0)) return false;
        for (int r = 0; r < count; ++r) {
            const int token = (start + r) / heads;
            const int head = (start + r) % heads;
            const int position = positions[token];
            if (position < 0 || position >= rope_positions) return false;
            const auto * source = reinterpret_cast<const float *>(
                    static_cast<const char *>(input->data) + token * input->nb[2] + head * input->nb[1]);
            const auto * cosine = tables.cosine.data() + position * rope_width;
            const auto * sine = tables.sine.data() + position * rope_width;
            for (int c = 0; c < rope_width; c += lanes) {
                const int index = (c % width) * rows + (r * rope_width / width + c / width) * lanes;
                std::copy_n(source + c, lanes, values(0) + index);
                for (int j = 0; j < lanes; ++j) values(1)[index + j] = values(0)[index + (j ^ 1)];
                std::copy_n(cosine + c, lanes, values(2) + index);
                std::copy_n(sine + c, lanes, values(3) + index);
            }
        }
        for (int slot = 0; slot < 4; ++slot) {
            for (int c = 0; c < width; c += lanes) {
                std::fill_n(values(slot) + c * rows + count * rope_width / width * lanes,
                        (rows - count * rope_width / width) * lanes, 0);
            }
        }
        if (rknpu_buffer_end_cpu_ranges(fd, &data, &range, 1) ||
                rknpu_buffer_begin_cpu(fd, &tables.commands, 1, 0)) return false;

        std::array<uint64_t, 256> regs;
        std::array<rknpu_task, 3> tasks;
        for (int step = 0; step < int(tasks.size()); ++step) {
            rknpu_matmul_program params{};
            params.m = rows;
            params.k = params.n = width;
            params.input = { data.dma_address + address(step), RKNPU_TYPE_F16, RKNPU_LAYOUT_CUBE, 0 };
            params.weights = { data.dma_address, RKNPU_TYPE_F16, RKNPU_LAYOUT_PACKED_WEIGHTS, 0 };
            params.output = { data.dma_address + address(4 + step), RKNPU_TYPE_F16, RKNPU_LAYOUT_CUBE, 0 };
            params.add_iova = data.dma_address + address(step < 2 ? step + 2 : 5);
            if (step == 2) params.input.iova = data.dma_address + address(4);
            params.commands = { regs.data(), regs.size(), 0 };
            params.accumulate = 1;
            params.ew_mul = step < 2;
            if (rknpu_encode_matmul(&params) ||
                    (step != 0 && params.commands.word_count != tasks[0].regcmd_count) ||
                    rknpu_chain_pack(1, &tables.commands, &tasks[step], step, step + 1 == int(tasks.size()), regs.data(), params.commands.word_count, 0)) return false;
        }

        const rknpu_buffer_range download{address(6), elements * sizeof(_Float16)};
        if (rknpu_chain_verify(&tables.commands, tasks.data(), tasks.size()) || rknpu_buffer_end_cpu(fd, &tables.commands) ||
                rknpu_submit_tasks(fd, tasks.data(), tasks.size(), &data.handle, 1, &data.handle, 1, RKNPU_SUBMIT_CHAINED) ||
                rknpu_buffer_begin_cpu_ranges(fd, &data, &download, 1, 2000000000LL)) return false;
        const auto * result = values(6);
        for (int r = 0; r < count; ++r) {
            for (int c = 0; c < rope_width; c += lanes) {
                const int index = (c % width) * rows + (r * rope_width / width + c / width) * lanes;
                std::copy_n(result + index, lanes, output + (start + r) * rope_width + c);
            }
        }
    }
    return true;
}

bool rknpu_rope(int fd, rknpu_rope_tables & tables, ggml_tensor * op) {
    if (tables.cosine.empty()) {
        rknpu_prepare_rope_fp16(tables);
    }
    if (op->ne[2] > 1 && rknpu_chain_enabled()) {
        return rknpu_rope_batch(fd, tables, op);
    }
    const auto * input = op->src[0];
    const auto * positions = static_cast<const int32_t *>(op->src[1]->data);
    auto * output = static_cast<float *>(op->data);
    const int heads = op->ne[1];
    const int tokens = op->ne[2];
    constexpr int max_rows = 255;
    const int tile_rows = std::min(heads * tokens, max_rows);
    std::vector<_Float16> values(tile_rows * rope_width), swapped(values.size());
    std::vector<_Float16> cosine(values.size()), sine(values.size()), first(values.size()), second(values.size());
    for (int row_start = 0; row_start < heads * tokens; row_start += tile_rows) {
        const int rows = std::min(tile_rows, heads * tokens - row_start);
        for (int r = 0; r < rows; ++r) {
            const int row = row_start + r;
            const int token = row / heads;
            const int head = row % heads;
            const int position = positions[token];
            if (position < 0 || position >= rope_positions) {
                return false;
            }
            const auto * source = reinterpret_cast<const float *>(
                    static_cast<const char *>(input->data) + token * input->nb[2] + head * input->nb[1]);
            const int offset = r * rope_width;
            std::copy_n(source, rope_width, values.data() + offset);
            for (int channel = 0; channel < rope_width; channel += 2) {
                swapped[offset + channel] = values[offset + channel + 1];
                swapped[offset + channel + 1] = values[offset + channel];
            }
            std::copy_n(tables.cosine.data() + position * rope_width, rope_width, cosine.data() + offset);
            std::copy_n(tables.sine.data() + position * rope_width, rope_width, sine.data() + offset);
        }
        const int elements = rows * rope_width;
        if (rknpu_mul_f16(fd, values.data(), cosine.data(), first.data(), elements) ||
                rknpu_mul_f16(fd, swapped.data(), sine.data(), second.data(), elements) ||
                rknpu_add_f16(fd, first.data(), second.data(), values.data(), elements)) {
            return false;
        }
        std::copy_n(values.begin(), elements, output + row_start * rope_width);
    }
    return true;
}
