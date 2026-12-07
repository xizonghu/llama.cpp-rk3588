#include "binary.h"
#include "ggml-impl.h"


#include <cstdlib>
#include <cstring>

bool rknpu_supports_binary(const ggml_tensor * op) {
    const char * enabled = std::getenv("GGML_RKNPU_ELEMENTWISE");
    const auto * a = op->src[0];
    const auto * b = op->src[1];
    return enabled && std::strcmp(enabled, "1") == 0 &&
           a && b && op->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
           ggml_are_same_shape(op, a) && ggml_is_matrix(op) && ggml_is_matrix(b) &&
           ggml_is_contiguous(op) && ggml_is_contiguous(a) && ggml_is_contiguous(b) &&
           op->ne[0] > 0 && op->ne[0] <= 262144 && op->ne[1] > 0 && op->ne[1] <= 512 &&
           b->ne[0] > 0 && b->ne[1] > 0 && op->ne[0] % b->ne[0] == 0 && op->ne[1] % b->ne[1] == 0;
}

bool rknpu_add(int fd, ggml_tensor * op) {
    return rknpu_binary(fd, op, rknpu_add_f16);
}
