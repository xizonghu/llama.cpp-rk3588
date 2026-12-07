#include "rknpu-impl.h"

#include "ggml-impl.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>

bool rknpu_supports_rms_norm(const ggml_tensor * op) {
    const char * enabled = std::getenv("GGML_RKNPU_RMS_NORM");
    const auto * input = op->src[0];
    const float eps = ggml_get_op_params_f32(op, 0);
    return enabled && std::strcmp(enabled, "1") == 0 &&
           input && input->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
           (op->ne[0] == 128 || op->ne[0] == 2048) && ggml_nrows(op) > 0 && ggml_nrows(op) <= 8192 &&
           ggml_are_same_shape(input, op) && input->nb[0] == sizeof(float) && ggml_is_contiguous(op) &&
           eps >= 1e-6f && eps <= 1e-4f;
}

bool rknpu_rms_norm(int fd, ggml_tensor * op) {
    const auto * input = op->src[0];
    auto * output = static_cast<float *>(op->data);
    const int width = op->ne[0];
    const int rows = ggml_nrows(op);
    const int side = width == 128 ? 16 : 64;
    const int plane = side * side;
    const int tile = std::min(rows, 16384 / plane);
    if (!rknpu_pool_supported() || rknpu_avg_pool_plan(tile, side, side)) {
        return false;
    }

    // Scale each row by a power of two before squaring. Scale epsilon by the same square.
    constexpr int min_shift = -12;
    constexpr int max_shift = 10;
    std::array<_Float16, max_shift - min_shift + 1> limits, scales, scaled_eps;
    const float eps = ggml_get_op_params_f32(op, 0);
    for (int shift = min_shift; shift <= max_shift; ++shift) {
        const int index = shift - min_shift;
        limits[index] = static_cast<_Float16>(std::ldexp(16.0f, -shift));
        scales[index] = static_cast<_Float16>(std::ldexp(1.0f, shift));
        scaled_eps[index] = static_cast<_Float16>(std::ldexp(eps, 2 * shift));
    }

    std::vector<_Float16> data(tile * plane), factors(tile * plane), square(tile * plane);
    std::vector<_Float16> high(tile), low(tile), ms(tile), bias(tile), domain_scale(tile), restore(tile);
    const std::vector<_Float16> padding_scale(tile, 2);
    for (int offset = 0; offset < rows; offset += tile) {
        const int count = std::min(tile, rows - offset);
        const int elements = count * plane;
        for (int row = 0; row < count; ++row) {
            const int index = offset + row;
            const int i1 = index % input->ne[1];
            const int i2 = index / input->ne[1] % input->ne[2];
            const int i3 = index / input->ne[1] / input->ne[2];
            const auto * src = reinterpret_cast<const float *>(static_cast<const char *>(input->data) +
                    i1 * input->nb[1] + i2 * input->nb[2] + i3 * input->nb[3]);
            std::copy_n(src, width, data.data() + row * plane);
        }
        if (rknpu_max_pool_f16(fd, count, side, side, data.data(), high.data()) ||
                rknpu_min_pool_f16(fd, count, side, side, data.data(), low.data())) {
            return false;
        }
        for (int row = 0; row < count; ++row) {
            if (!std::isfinite(float(high[row])) || !std::isfinite(float(low[row]))) {
                return false;
            }
            int index = limits.size() - 1;
            while (index > 0 && (high[row] >= limits[index] || low[row] <= -limits[index])) {
                --index;
            }
            std::fill_n(factors.data() + row * plane, plane, scales[index]);
            bias[row] = scaled_eps[index];
        }
        if (rknpu_mul_f16(fd, data.data(), factors.data(), data.data(), elements) ||
                rknpu_mul_f16(fd, data.data(), data.data(), square.data(), elements) ||
                rknpu_avg_pool_f16(fd, count, side, side, square.data(), ms.data()) ||
                rknpu_mul_f16(fd, ms.data(), padding_scale.data(), ms.data(), count) ||
                rknpu_add_f16(fd, ms.data(), bias.data(), ms.data(), count)) {
            return false;
        }

        // Map the mean square into [1, 4) to limit the rsqrt LUT error.
        for (int row = 0; row < count; ++row) {
            constexpr std::array<float, 8> upper = { 0.015625f, 0.0625f, 0.25f, 1, 4, 16, 64, 256 };
            constexpr std::array<float, 9> roots = { 16, 8, 4, 2, 1, 0.5f, 0.25f, 0.125f, 0.0625f };
            constexpr std::array<float, 9> squares = { 256, 64, 16, 4, 1, 0.25f, 0.0625f, 0.015625f, 0.00390625f };
            if (!(ms[row] >= 0.00390625f && ms[row] < 1024)) {
                return false;
            }
            const auto range = std::upper_bound(upper.begin(), upper.end(), float(ms[row])) - upper.begin();
            restore[row] = static_cast<_Float16>(roots[range]);
            domain_scale[row] = static_cast<_Float16>(squares[range]);
        }
        if (rknpu_mul_f16(fd, ms.data(), domain_scale.data(), ms.data(), count) ||
                rknpu_activate_f16(fd, RKNPU_ACT_RSQRT, ms.data(), ms.data(), count) ||
                rknpu_mul_f16(fd, ms.data(), restore.data(), ms.data(), count)) {
            return false;
        }
        for (int row = 0; row < count; ++row) {
            std::fill_n(factors.data() + row * plane, plane, ms[row]);
        }
        if (rknpu_mul_f16(fd, data.data(), factors.data(), square.data(), elements)) {
            return false;
        }
        for (int row = 0; row < count; ++row) {
            std::copy_n(square.data() + row * plane, width, output + (offset + row) * width);
        }
    }
    return true;
}

