#pragma once

#include "rknpu-impl.h"

#include <algorithm>

inline bool rknpu_binary(int fd, ggml_tensor * op,
        int (*compute)(int, const void *, const void *, void *, int)) {
    const auto * first = static_cast<const float *>(op->src[0]->data);
    const auto * second = static_cast<const float *>(op->src[1]->data);
    auto * result = static_cast<float *>(op->data);
    const int elements = ggml_nelements(op);
    const int tile = std::min(elements, 32640);
    const int width = op->ne[0];
    const int second_width = op->src[1]->ne[0];
    const int second_rows = op->src[1]->ne[1];
    std::vector<_Float16> a(tile), b(tile), output(tile);
    for (int offset = 0; offset < elements; offset += tile) {
        const int count = std::min(tile, elements - offset);
        std::copy_n(first + offset, count, a.begin());
        for (int i = 0; i < count; ++i) {
            const int index = offset + i;
            const int row = (index / width) % second_rows;
            const int column = (index % width) % second_width;
            b[i] = second[row * second_width + column];
        }
        if (compute(fd, a.data(), b.data(), output.data(), count)) {
            return false;
        }
        std::copy_n(output.begin(), count, result + offset);
    }
    return true;
}
