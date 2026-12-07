#pragma once

#include "ggml-backend.h"
#include "ggml-quants.h"

#include <cstddef>

struct rknpu_kv_page {
    static constexpr int rows = 1024;
    static constexpr int heads = 2;
    static constexpr int width = 128;
    static constexpr int blocks = heads * width / QK8_0;
    static constexpr int row_bytes = blocks * sizeof(block_q8_0);

    static constexpr int weight_bytes = rows * width;

    int8_t codes[heads][weight_bytes];
    ggml_fp16_t scales[heads];
    uint8_t padding[rows * (row_bytes - heads * width) - sizeof(scales)];
};

static_assert(sizeof(rknpu_kv_page) == rknpu_kv_page::rows * rknpu_kv_page::row_bytes);

bool rknpu_kv_is_packed(const ggml_tensor * tensor);
bool rknpu_kv_can_pack(const ggml_tensor * tensor);
void rknpu_kv_get(const ggml_tensor * tensor, void * data, size_t offset, size_t size);
void rknpu_kv_buffer_get(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size);
void rknpu_kv_set(ggml_tensor * tensor, const void * data, size_t offset, size_t size);
void rknpu_kv_memset(ggml_tensor * tensor, uint8_t value, size_t offset, size_t size);

const rknpu_kv_page * rknpu_kv_pages(const ggml_tensor * tensor);
int rknpu_kv_first_row(const ggml_tensor * tensor);
bool rknpu_kv_is_value(const ggml_tensor * tensor);
bool rknpu_supports_kv_write(const ggml_tensor * op);
bool rknpu_kv_write(ggml_tensor * op);
