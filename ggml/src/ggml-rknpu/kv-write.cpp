#include "kv-write.h"
#include "rknpu-impl.h"

#include <cstdlib>
#include <cstring>

bool rknpu_supports_kv_write(const ggml_tensor * op) {
    const auto * src = op->src[0];
    const auto * indices = op->src[1];
    const auto * root = op->src[2];
    return rknpu_w8a8_enabled() && !std::getenv("GGML_RKNPU_TENSOR") &&
           src && indices && root && op->view_src == root &&
           root->op == GGML_OP_NONE && !root->view_src && rknpu_kv_buffer(root->buffer) &&
           root->type == GGML_TYPE_F16 && (root->ne[0] == 256 || root->ne[0] == 512) &&
           ggml_is_matrix(root) && ggml_is_contiguous(root) &&
           ggml_is_matrix(src) && src->ne[0] == root->ne[0] &&
           (src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16) &&
           src->nb[0] == ggml_type_size(src->type) &&
           ggml_is_vector(indices) && ggml_is_contiguous(indices) &&
           indices->type == GGML_TYPE_I64 && indices->ne[0] == src->ne[1];
}

bool rknpu_kv_set_rows(ggml_tensor * op) {
    const auto * src = op->src[0];
    const auto * indices = static_cast<const int64_t *>(op->src[1]->data);
    for (int64_t i = 0; i < src->ne[1]; ++i) {
        if (indices[i] < 0 || indices[i] >= op->ne[1]) {
            return false;
        }
    }
    for (int64_t i = 0; i < src->ne[1]; ++i) {
        const auto * input = static_cast<const char *>(src->data) + i * src->nb[1];
        auto * output = static_cast<char *>(op->data) + indices[i] * op->nb[1];
        if (src->type == GGML_TYPE_F32) {
            ggml_fp32_to_fp16_row(reinterpret_cast<const float *>(input),
                    reinterpret_cast<ggml_fp16_t *>(output), src->ne[0]);
        } else {
            std::memmove(output, input, ggml_row_size(src->type, src->ne[0]));
        }
    }
    return true;
}
