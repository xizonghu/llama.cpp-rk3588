#pragma once

#include "ggml-backend.h"

#include <cstdint>

// Cache write information for a single KV tensor.
struct rknpu_kv_write {
    static constexpr uint64_t signature = 0x3f3642da523fdfe6;
    uint64_t owner;
    uint64_t previous;
    uint64_t generation;
    uint64_t clear_generation;
    uint32_t first_row;
};

rknpu_kv_write rknpu_kv_read_write(const ggml_tensor * tensor);
void rknpu_kv_invalidate(ggml_backend_buffer_t buffer, ggml_tensor * tensor);
void rknpu_kv_graph_begin(ggml_backend_buffer_type_t buft, const ggml_cgraph * graph);
