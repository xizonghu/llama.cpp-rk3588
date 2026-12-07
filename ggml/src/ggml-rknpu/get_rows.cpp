#include "rknpu-impl.h"

#include "ggml-impl.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

bool rknpu_supports_get_rows(const ggml_tensor * op) {
    const char * enabled = std::getenv("GGML_RKNPU_GET_ROWS");
    const auto * weights = op->src[0];
    const auto * indices = op->src[1];
    return enabled && std::strcmp(enabled, "1") == 0 &&
           weights && indices && indices->type == GGML_TYPE_I32 &&
           ggml_is_matrix(weights) && ggml_is_vector(indices) && ggml_is_matrix(op) &&
           ggml_is_contiguous(weights) && ggml_is_contiguous(indices) && ggml_is_contiguous(op) &&
           op->ne[0] == weights->ne[0] && op->ne[0] > 0 && op->ne[0] <= 4096 &&
           op->ne[1] == indices->ne[0] && op->ne[1] > 0 && op->ne[1] <= 512 &&
           ((weights->type == GGML_TYPE_Q8_0 && op->type == GGML_TYPE_F32 && op->ne[0] % QK8_0 == 0) ||
            (weights->type == op->type && (op->type == GGML_TYPE_I32 || op->type == GGML_TYPE_F32)));
}

bool rknpu_get_rows(int fd, ggml_tensor * op) {
    const auto * weights = op->src[0];
    const auto * indices = static_cast<const int32_t *>(op->src[1]->data);
    const int width = op->ne[0], rows = op->ne[1];
    if (weights->type == op->type) {
        const auto * input = static_cast<const char *>(weights->data);
        auto * output = static_cast<char *>(op->data);
        for (int row = 0; row < rows; ++row) {
            const int index = indices[row];
            if (index < 0 || index >= weights->ne[1]) {
                return false;
            }
            std::memcpy(output + row * op->nb[1], input + index * weights->nb[1], op->nb[1]);
        }
        return true;
    }
    const auto * blocks = static_cast<const block_q8_0 *>(weights->data);
    auto * output = static_cast<float *>(op->data);
    const int groups = width / QK8_0;
    const int tile = std::min(rows, 16384 / width);
    std::vector<_Float16> codes(tile * width), scales(tile * width);
    for (int offset = 0; offset < rows; offset += tile) {
        const int count = std::min(tile, rows - offset);
        for (int row = 0; row < count; ++row) {
            const int index = indices[offset + row];
            if (index < 0 || index >= weights->ne[1]) {
                return false;
            }
            const auto * source = blocks + static_cast<size_t>(index) * groups;
            for (int group = 0; group < groups; ++group) {
                const int start = row * width + group * QK8_0;
                _Float16 scale;
                std::memcpy(&scale, &source[group].d, sizeof(scale));
                std::copy_n(source[group].qs, QK8_0, codes.data() + start);
                std::fill_n(scales.data() + start, QK8_0, scale);
            }
        }
        const int elements = count * width;
        if (rknpu_mul_f16(fd, codes.data(), scales.data(), codes.data(), elements)) {
            return false;
        }
        std::copy_n(codes.data(), elements, output + offset * width);
    }
    return true;
}
