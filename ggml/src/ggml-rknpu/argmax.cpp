#include "rknpu-impl.h"


#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <cstdlib>
#include <cstring>

static constexpr int rank_tile = 256;
static constexpr _Float16 rank_padding = -4096;
static_assert(sizeof(float) == sizeof(uint32_t) && std::numeric_limits<float>::is_iec559);

bool rknpu_supports_argmax(const ggml_tensor * op) {
    const char * enabled = std::getenv("GGML_RKNPU_ARGMAX");
    const auto * input = op->src[0];
    return enabled && std::strcmp(enabled, "1") == 0 &&
           input && input->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 &&
           ggml_is_matrix(input) && ggml_is_contiguous(input) && ggml_is_contiguous(op) &&
           input->ne[0] > 0 && input->ne[0] <= 262144 && input->ne[1] > 0 && input->ne[1] <= 512;
}

bool rknpu_positive_step(int fd, _Float16 * data, int count) {
    const std::vector<_Float16> zero(count, 0), one(count, 1), scale(count, 4096);
    // Two powers of two map even the smallest positive FP16 value to 1.
    return rknpu_max_f16(fd, data, zero.data(), data, count) == 0 &&
           rknpu_min_f16(fd, data, one.data(), data, count) == 0 &&
           rknpu_mul_f16(fd, data, scale.data(), data, count) == 0 &&
           rknpu_min_f16(fd, data, one.data(), data, count) == 0 &&
           rknpu_mul_f16(fd, data, scale.data(), data, count) == 0 &&
           rknpu_min_f16(fd, data, one.data(), data, count) == 0;
}

static bool rknpu_rank_max(int fd, const _Float16 * input, int chunks, int side,
        std::vector<_Float16> & maxima, _Float16 & result) {
    return rknpu_max_pool_f16(fd, chunks, 16, 16, input, maxima.data()) == 0 &&
           rknpu_max_pool_f16(fd, 1, side, side, maxima.data(), &result) == 0;
}

static int rknpu_last_max(int fd, const _Float16 * input, const _Float16 * positions, int side, _Float16 maximum) {
    const int count = side * side;
    std::vector<_Float16> mask(count), bound(count, maximum);
    if (rknpu_sub_f16(fd, bound.data(), input, mask.data(), count) ||
            !rknpu_positive_step(fd, mask.data(), count)) {
        return -1;
    }
    std::fill(bound.begin(), bound.end(), 1);
    _Float16 last;
    if (rknpu_sub_f16(fd, bound.data(), mask.data(), mask.data(), count) ||
            rknpu_mul_f16(fd, positions, mask.data(), mask.data(), count) ||
            rknpu_max_pool_f16(fd, 1, side, side, mask.data(), &last) || !(last >= 1 && last <= count)) {
        return -1;
    }
    return static_cast<int>(last) - 1;
}

bool rknpu_argmax(int fd, ggml_tensor * op) {
    const auto * input = op->src[0];
    const auto * source = static_cast<const float *>(input->data);
    auto * output = static_cast<int32_t *>(op->data);
    const int width = input->ne[0], rows = input->ne[1];
    const int tiles = (width + rank_tile - 1) / rank_tile;
    const int padded = tiles * rank_tile;
    int side = 2;
    while (side * side < tiles) {
        side *= 2;
    }
    if (!rknpu_pool_supported() || rknpu_avg_pool_plan(tiles, 16, 16) ||
            rknpu_avg_pool_plan(1, side, side)) {
        return false;
    }

    std::vector<uint32_t> keys(width);
    std::vector<_Float16> digits(padded), bias(padded), constant(padded), maxima(side * side, rank_padding);
    const std::vector<_Float16> one(padded, 1), inactive(padded, rank_padding);
    std::vector<_Float16> mask(padded), positions(padded), tile_positions(side * side), active_tiles(side * side);
    for (int i = 0; i < width; ++i) {
        positions[i] = i % rank_tile + 1;
    }
    for (int i = 0; i < tiles; ++i) {
        tile_positions[i] = i + 1;
    }

    for (int row = 0; row < rows; ++row) {
        const auto * values = source + static_cast<size_t>(row) * width;
        std::copy_n(values, width, digits.data());
        const bool exact_fp16 = std::equal(values, values + width, digits.data(), [](float a, _Float16 b) {
            return a == static_cast<float>(b) && a >= -16384.0f && a <= 16384.0f;
        });
        if (exact_fp16) {
            // The padded value keeps max - min inside the FP16 range.
            constexpr _Float16 fp16_padding = -32768;
            std::fill(digits.begin() + width, digits.end(), fp16_padding);
            std::fill(maxima.begin() + tiles, maxima.end(), fp16_padding);
            _Float16 maximum;
            if (!rknpu_rank_max(fd, digits.data(), tiles, side, maxima, maximum)) {
                return false;
            }
            const int tile = rknpu_last_max(fd, maxima.data(), tile_positions.data(), side, maximum);
            if (tile < 0 || tile >= tiles) {
                return false;
            }
            const int offset = tile * rank_tile;
            const int index = rknpu_last_max(fd, digits.data() + offset, positions.data() + offset, 16, maximum);
            if (index < 0 || index >= width - offset) {
                return false;
            }
            output[row] = offset + index;
            continue;
        }

        for (int i = 0; i < width; ++i) {
            // Pack the IEEE FP32 order key into three FP16 digits without rounding.
            uint32_t bits;
            std::memcpy(&bits, values + i, sizeof(bits));
            if ((bits & 0x7fffffff) > 0x7f800000) {
                return false;
            }
            if ((bits & 0x7fffffff) == 0) {
                bits = 0;
            }
            keys[i] = bits ^ (bits & 0x80000000 ? 0xffffffff : 0x80000000);
        }
        std::fill_n(mask.data(), width, 1);
        std::fill(mask.begin() + width, mask.end(), 0);
        for (int shift : {22, 11, 0}) {
            for (int i = 0; i < width; ++i) {
                digits[i] = static_cast<int>((keys[i] >> shift) & 2047);
            }
            _Float16 maximum;
            if (rknpu_sub_f16(fd, one.data(), mask.data(), bias.data(), padded) ||
                    rknpu_mul_f16(fd, bias.data(), inactive.data(), bias.data(), padded) ||
                    rknpu_add_f16(fd, digits.data(), bias.data(), digits.data(), padded) ||
                    !rknpu_rank_max(fd, digits.data(), tiles, side, maxima, maximum)) {
                return false;
            }
            std::fill(constant.begin(), constant.end(), maximum);
            if (rknpu_sub_f16(fd, constant.data(), digits.data(), mask.data(), padded) ||
                    rknpu_min_f16(fd, mask.data(), one.data(), mask.data(), padded) ||
                    rknpu_sub_f16(fd, one.data(), mask.data(), mask.data(), padded)) {
                return false;
            }
        }

        // Reduce the matching positions, taking the last one on a tie.
        if (rknpu_mul_f16(fd, mask.data(), positions.data(), mask.data(), padded) ||
                rknpu_max_pool_f16(fd, tiles, 16, 16, mask.data(), maxima.data())) {
            return false;
        }
        std::copy_n(maxima.data(), tiles, active_tiles.data());
        _Float16 tile;
        if (!rknpu_positive_step(fd, active_tiles.data(), active_tiles.size()) ||
                rknpu_mul_f16(fd, active_tiles.data(), tile_positions.data(), active_tiles.data(), active_tiles.size()) ||
                rknpu_max_pool_f16(fd, 1, side, side, active_tiles.data(), &tile) ||
                !(tile >= 1 && tile <= tiles)) {
            return false;
        }
        const int chunk = static_cast<int>(tile) - 1;
        output[row] = chunk * rank_tile + static_cast<int>(maxima[chunk]) - 1;
    }
    return true;
}
