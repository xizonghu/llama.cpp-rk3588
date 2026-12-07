#include "rknpu-impl.h"
#include "ggml-impl.h"


#include <algorithm>
#include <cstdlib>
#include <cstring>

bool rknpu_supports_swiglu(const ggml_tensor * op) {
    const char * enabled = std::getenv("GGML_RKNPU_SWIGLU");
    const auto * gate = op->src[0];
    const auto * up = op->src[1];
    return enabled && std::strcmp(enabled, "1") == 0 && ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU &&
           gate && up && op->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 &&
           ggml_are_same_shape(gate, op) && ggml_are_same_shape(up, op) &&
           ggml_is_contiguous(gate) && ggml_is_contiguous(up) && ggml_is_contiguous(op) &&
           ggml_is_matrix(op) && op->ne[0] == 6144 && op->ne[1] > 0 && op->ne[1] <= 512;
}

bool rknpu_swiglu(int fd, ggml_tensor * op) {
    const auto * gate = static_cast<const float *>(op->src[0]->data);
    const auto * up = static_cast<const float *>(op->src[1]->data);
    auto * result = static_cast<float *>(op->data);
    const int elements = ggml_nelements(op);
    const int tile = std::min(elements, 32768);
    std::vector<_Float16> gate_fp16(tile), up_fp16(tile), sigmoid(tile), silu(tile);

    for (int offset = 0; offset < elements; offset += tile) {
        const int count = std::min(tile, elements - offset);
        std::copy_n(gate + offset, count, gate_fp16.begin());
        std::copy_n(up + offset, count, up_fp16.begin());
        if (rknpu_activate_f16(fd, RKNPU_ACT_SIGMOID, gate_fp16.data(), sigmoid.data(), count) ||
                rknpu_mul_f16(fd, gate_fp16.data(), sigmoid.data(), silu.data(), count) ||
                rknpu_mul_f16(fd, silu.data(), up_fp16.data(), sigmoid.data(), count)) {
            return false;
        }
        std::copy_n(sigmoid.begin(), count, result + offset);
    }
    return true;
}

