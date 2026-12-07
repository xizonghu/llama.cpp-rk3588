#include "kv-write.h"
#include "rknpu-impl.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cstring>

static_assert(sizeof(rknpu_kv_write) <= GGML_MAX_OP_PARAMS);

static constexpr uint32_t unknown_row = UINT32_MAX;

static bool rknpu_kv_can_track(const ggml_tensor * tensor) {
    return tensor && tensor->op == GGML_OP_NONE && !tensor->view_src &&
           tensor->type == GGML_TYPE_F16 && tensor->ne[0] == 256 &&
           tensor->ne[1] <= 4096 && ggml_is_matrix(tensor) && ggml_is_contiguous(tensor);
}

static rknpu_kv_write rknpu_kv_load(const ggml_tensor * tensor) {
    rknpu_kv_write write{};
    std::memcpy(&write, tensor->op_params, sizeof(write));
    return write.owner == rknpu_kv_write::signature ? write : rknpu_kv_write{};
}

static void rknpu_kv_store(ggml_tensor * tensor, const rknpu_kv_write & write) {
    std::memcpy(tensor->op_params, &write, sizeof(write));
}

rknpu_kv_write rknpu_kv_read_write(const ggml_tensor * tensor) {
    auto * buffer = rknpu_kv_can_track(tensor) ? rknpu_kv_buffer(tensor->buffer) : nullptr;
    if (!buffer) {
        return {};
    }
    const std::lock_guard<std::mutex> lock(buffer->mutex);
    const auto write = rknpu_kv_load(tensor);
    return write.first_row != unknown_row && write.clear_generation == buffer->kv_clear_generation ? write : rknpu_kv_write{};
}

void rknpu_kv_invalidate(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    auto * root = tensor->view_src ? tensor->view_src : tensor;
    if (root->buffer == buffer && rknpu_kv_can_track(root) && rknpu_kv_load(root).owner) {
        rknpu_kv_store(root, {});
    }
}

static uint32_t rknpu_kv_first_row(const ggml_cgraph * graph, const ggml_tensor * node, const ggml_tensor * root) {
    if (node->op != GGML_OP_SET_ROWS || node->src[2] != root) {
        return 0;
    }
    auto * indices = node->src[1];
    if (!indices || indices->op != GGML_OP_NONE || indices->type != GGML_TYPE_I64 || !indices->data ||
            !(indices->flags & GGML_TENSOR_FLAG_INPUT) || !ggml_hash_contains(&graph->visited_hash_set, indices) ||
            !ggml_is_vector(indices) || !ggml_is_contiguous(indices) || !indices->buffer ||
            !ggml_backend_buffer_is_host(indices->buffer) || indices->ne[0] <= 0) {
        return 0;
    }

    const auto * rows = static_cast<const int64_t *>(indices->data);
    const auto first = *std::min_element(rows, rows + indices->ne[0]);
    return first >= 0 && first < root->ne[1] ? static_cast<uint32_t>(first) : 0;
}

void rknpu_kv_graph_begin(ggml_backend_buffer_type_t buft, const ggml_cgraph * graph) {
    static std::atomic<uint64_t> sequence{1};
    const auto generation = sequence.fetch_add(1, std::memory_order_relaxed);

    const auto tracked = [buft](const ggml_tensor * root) {
        return rknpu_kv_can_track(root) && root->buffer && root->buffer->buft == buft;
    };

    for (int i = 0; i < graph->n_nodes; ++i) {
        const auto * node = graph->nodes[i];
        if (!(node->flags & GGML_TENSOR_FLAG_COMPUTE) || ggml_op_is_empty(node->op)) {
            continue;
        }

        auto * root = node->view_src;
        if (tracked(root)) {
            auto & buffer = *static_cast<rknpu_buffer *>(root->buffer->context);
            const std::lock_guard<std::mutex> lock(buffer.mutex);
            const auto old = rknpu_kv_load(root);
            // Multiple writers can bracket an attention read within one graph.
            const auto first = old.generation == generation ? unknown_row : rknpu_kv_first_row(graph, node, root);
            const auto previous = old.clear_generation == buffer.kv_clear_generation && old.first_row != unknown_row
                ? old.generation : 0;
            rknpu_kv_store(root, {rknpu_kv_write::signature, previous, generation, buffer.kv_clear_generation, first});
        }

        if (node->op == GGML_OP_FLASH_ATTN_EXT) {
            for (int src = 1; src <= 2; ++src) {
                auto * cache = node->src[src] ? node->src[src]->view_src : nullptr;
                if (!tracked(cache)) {
                    continue;
                }
                auto & buffer = *static_cast<rknpu_buffer *>(cache->buffer->context);
                const std::lock_guard<std::mutex> lock(buffer.mutex);
                if (rknpu_kv_load(cache).generation != generation) {
                    rknpu_kv_store(cache, {rknpu_kv_write::signature, 0, generation, buffer.kv_clear_generation, unknown_row});
                }
            }
        }
    }
}
