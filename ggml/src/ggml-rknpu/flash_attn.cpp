#include "rknpu-impl.h"

#include "ggml-impl.h"
#include "int32_math.h"

#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr int flash_key_tile = 2048;
static constexpr int flash_head_size = 128, flash_q_heads = 16, flash_kv_heads = 2;
static constexpr int flash_av_columns = flash_head_size + 16;

static bool rknpu_extended_flash_attn() {
    const char * enabled = std::getenv("GGML_RKNPU_FLASH_ATTN");
    return enabled && std::strcmp(enabled, "1") == 0;
}

static bool rknpu_flash_attn_fp16() {
    const char * enabled = std::getenv("GGML_RKNPU_FLASH_ATTN_FP16");
    return enabled && std::strcmp(enabled, "1") == 0;
}

bool rknpu_supports_flash_attn(const ggml_tensor * op) {
    if (!rknpu_flash_attn_fp16()) {
        return rknpu_w8a8_enabled() && !std::getenv("GGML_RKNPU_TENSOR") && rknpu_supports_flash_attn_i8(op);
    }
    const auto * q = op->src[0];
    const auto * k = op->src[1];
    const auto * v = op->src[2];
    const auto * mask = op->src[3];
    const bool extended_shapes = rknpu_extended_flash_attn();
    return rknpu_w8a8_enabled() && !std::getenv("GGML_RKNPU_TENSOR") && mask && !op->src[4] && !op->src[5] &&
           op->type == GGML_TYPE_F32 && q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 &&
           q->ne[0] == 128 && q->ne[1] >= (extended_shapes ? 1 : 16) && q->ne[1] <= (extended_shapes ? 512 : 64) &&
           q->ne[2] == 16 && q->ne[3] == 1 &&
           k->ne[0] == 128 && k->ne[1] >= (extended_shapes ? 1 : 512) && k->ne[1] <= (extended_shapes ? 131072 : flash_key_tile) && k->ne[2] == 2 && k->ne[3] == 1 &&
           ggml_are_same_shape(k, v) && mask->type == GGML_TYPE_F16 &&
           mask->ne[0] == k->ne[1] && mask->ne[1] >= q->ne[1] && mask->ne[2] == 1 && mask->ne[3] == 1 &&
           q->nb[0] == sizeof(float) && k->nb[0] == sizeof(_Float16) && v->nb[0] == sizeof(_Float16) &&
           ggml_is_contiguous(mask) && ggml_is_contiguous(op) &&
           ggml_get_op_params_f32(op, 1) == 0.0f && ggml_get_op_params_f32(op, 2) == 0.0f;
}

rknpu_flash_context::rknpu_flash_context() = default;

rknpu_flash_context::~rknpu_flash_context() {
    integer_math.reset();
    if (qk) {
        rknpu_f16_matmul_batch_free(qk);
    }
    if (av) {
        rknpu_f16_matmul_batch_free(av);
    }
    if (exp) {
        rknpu_f16_exp_batch_free(exp);
    }
    if (fd >= 0) {
        for (auto * buffer : { &rope_pair.commands, &rope_pair.output, &rope_pair.weights, &rope_pair.input, &rope.data, &rope.commands }) {
            rknpu_buffer_free(fd, buffer);
        }
        rknpu_device_close(fd);
    }
}

static const char * rknpu_flash_row(const ggml_tensor * tensor, int head, int row) {
    return static_cast<const char *>(tensor->data) + head * tensor->nb[2] + row * tensor->nb[1];
}

static bool rknpu_flash_row_maxima(int fd, const std::vector<_Float16> & scores, int columns,
        std::vector<_Float16> & maxima) {
    int side = 8;
    while (side * side < columns) {
        side *= 2;
    }
    const int pool_columns = side * side;
    const int rows = scores.size() / columns;
    if (!rknpu_pool_supported() || rknpu_avg_pool_plan(rows, side, side)) {
        return false;
    }
    maxima.resize(rows);
    if (pool_columns == columns) {
        return rknpu_max_pool_f16(fd, rows, side, side, scores.data(), maxima.data()) == 0;
    }
    std::vector<_Float16> padded(static_cast<size_t>(rows) * pool_columns, static_cast<_Float16>(-INFINITY));
    for (int row = 0; row < rows; ++row) {
        std::copy_n(scores.data() + row * columns, columns, padded.data() + row * pool_columns);
    }
    return rknpu_max_pool_f16(fd, rows, side, side, padded.data(), maxima.data()) == 0;
}

static bool rknpu_flash_mask_and_shift(rknpu_flash_context & ctx, const _Float16 * mask_data,
        int tokens, int cache_rows, int used_keys, int columns,
        std::vector<_Float16> & maxima) {
    constexpr _Float16 masked = static_cast<_Float16>(-65504.0f);
    const int rows = ctx.scores.size() / columns;
    std::vector<_Float16> operands(ctx.scores.size(), masked);
    for (int row = 0; row < rows; ++row) {
        auto * scores = ctx.scores.data() + row * columns;
        auto * mask = operands.data() + row * columns;
        const auto * source = mask_data + (row % tokens) * cache_rows;
        for (int key = 0; key < used_keys; ++key) {
            if (float(source[key]) == -INFINITY) {
                scores[key] = 0;
                continue;
            }
            if (!(std::abs(float(scores[key])) <= 16384.0f && std::abs(float(source[key])) <= 16384.0f)) {
                return false;
            }
            mask[key] = source[key];
        }
        std::fill(scores + used_keys, scores + columns, 0);
    }
    if (rknpu_add_f16(ctx.fd, ctx.scores.data(), operands.data(), ctx.scores.data(), ctx.scores.size()) ||
            !rknpu_flash_row_maxima(ctx.fd, ctx.scores, columns, maxima)) {
        return false;
    }
    for (int row = 0; row < rows; ++row) {
        ctx.live[row] = maxima[row] != masked;
        std::fill_n(operands.data() + row * columns, columns, ctx.live[row] ? maxima[row] : static_cast<_Float16>(0));
    }
    return rknpu_sub_f16(ctx.fd, ctx.scores.data(), operands.data(), ctx.scores.data(), ctx.scores.size()) == 0;
}

static bool rknpu_flash_reciprocal(int fd, const std::vector<_Float16> & input, std::vector<_Float16> & result) {
    const int count = input.size();
    std::vector<_Float16> scaled(count), reciprocal(count), constant(count);
    std::array<_Float16, 8> endpoint;
    endpoint.fill(16);
    if (rknpu_activate_f16(fd, RKNPU_ACT_RECIPROCAL, endpoint.data(), endpoint.data(), endpoint.size())) {
        return false;
    }
    result.assign(count, 0);
    // Sum clamped reciprocal intervals using scales 1, 16 and 256.
    for (const _Float16 scale : {static_cast<_Float16>(1.0f), static_cast<_Float16>(0.0625f), static_cast<_Float16>(0.00390625f)}) {
        std::fill(constant.begin(), constant.end(), scale);
        if (rknpu_mul_f16(fd, input.data(), constant.data(), scaled.data(), count) ||
                rknpu_clip_f16(fd, 1.0f, 16.0f, scaled.data(), scaled.data(), count) ||
                rknpu_activate_f16(fd, RKNPU_ACT_RECIPROCAL, scaled.data(), reciprocal.data(), count)) {
            return false;
        }
        if (scale != static_cast<_Float16>(0.00390625f)) {
            std::fill(scaled.begin(), scaled.end(), endpoint[0]);
            if (rknpu_sub_f16(fd, reciprocal.data(), scaled.data(), reciprocal.data(), count)) {
                return false;
            }
        }
        if (rknpu_mul_f16(fd, reciprocal.data(), constant.data(), reciprocal.data(), count) ||
                rknpu_add_f16(fd, result.data(), reciprocal.data(), result.data(), count)) {
            return false;
        }
    }
    return true;
}

static bool rknpu_flash_attn_block(rknpu_flash_context & ctx, const ggml_tensor * k, const ggml_tensor * v,
        const _Float16 * mask_data, int tokens, int key_start, int used_keys, bool extended,
        std::vector<_Float16> & maxima) {
    constexpr int d = flash_head_size, hq = flash_q_heads, hk = flash_kv_heads, dv = flash_av_columns;
    const int padded_keys = (used_keys + 31) / 32 * 32;
    const int rows = tokens * (hq / hk);
    const int cache_rows = k->ne[1];
    if (extended) {
        rknpu_matmul_tile tile;
        // The batch API sums split K tiles on the host.
        if (rknpu_plan_cube_matmul(rows, d, padded_keys, RKNPU_TYPE_F16, RKNPU_TYPE_F16, tile) < 0 || tile.k < d ||
                rknpu_plan_cube_matmul(rows, padded_keys, dv, RKNPU_TYPE_F16, RKNPU_TYPE_F16, tile) < 0 || tile.k < padded_keys) {
            return false;
        }
    }
    ctx.keys.resize(hk * padded_keys * d);
    ctx.values.resize(hk * padded_keys * dv);
    ctx.scores.resize(hq * tokens * padded_keys);
    ctx.av_results.resize(hq * tokens * dv);
    ctx.live.resize(hq * tokens);
    // Each KV head shares its projections across one group of consecutive Q heads.
    const void * q_ptr[hk], * k_ptr[hk], * v_ptr[hk];
    void * s_ptr[hk], * av_ptr[hk];
    for (int h = 0; h < hk; ++h) {
        auto * kk = ctx.keys.data() + h * padded_keys * d;
        auto * vv = ctx.values.data() + h * padded_keys * dv;
        std::fill_n(kk + used_keys * d, (padded_keys - used_keys) * d, 0);
        std::fill_n(vv, padded_keys * dv, 0);
        for (int j = 0; j < used_keys; ++j) {
            std::memcpy(kk + j * d, rknpu_flash_row(k, h, key_start + j), d * sizeof(_Float16));
            const auto * value = reinterpret_cast<const _Float16 *>(rknpu_flash_row(v, h, key_start + j));
            for (int i = 0; i < d; ++i) vv[i * padded_keys + j] = value[i];
            // Accumulate the softmax denominator as an extra value channel.
            vv[d * padded_keys + j] = 1;
        }
        q_ptr[h] = ctx.queries.data() + h * rows * d;
        k_ptr[h] = kk;
        v_ptr[h] = vv;
        s_ptr[h] = ctx.scores.data() + h * rows * padded_keys;
        av_ptr[h] = ctx.av_results.data() + h * rows * dv;
    }
    if (rknpu_f16_matmul_batch_run(ctx.qk, rows, d, padded_keys, hk, q_ptr, k_ptr, s_ptr)) return false;
    if (extended) {
        if (!rknpu_flash_mask_and_shift(ctx, mask_data, tokens, cache_rows, used_keys, padded_keys, maxima)) {
            return false;
        }
    } else {
        for (int row = 0; row < hq * tokens; ++row) {
            const auto * mm = mask_data + row % tokens * cache_rows;
            auto * scores = ctx.scores.data() + row * padded_keys;
            auto * score = reinterpret_cast<__fp16 *>(scores);
            const auto * mask_row = reinterpret_cast<const __fp16 *>(mm);
            const int aligned = used_keys & ~7;
            auto max_score = vdupq_n_f16(-INFINITY);
            auto max_raw = vdupq_n_f16(0);
            for (int j = 0; j < aligned; j += 8) {
                const auto raw = vld1q_f16(score + j);
                const auto added = vaddq_f16(raw, vld1q_f16(mask_row + j));
                max_score = vmaxq_f16(max_score, added);
                max_raw = vmaxq_f16(max_raw, vabsq_f16(raw));
                vst1q_f16(score + j, added);
            }
            float maximum = vmaxvq_f16(max_score);
            if (!std::isfinite(float(vmaxvq_f16(max_raw)))) return false;
            for (int j = aligned; j < used_keys; ++j) {
                if (!std::isfinite(float(scores[j]))) return false;
                scores[j] = static_cast<_Float16>(float(scores[j]) + float(mm[j]));
                if (std::isnan(float(scores[j]))) return false;
                maximum = std::max(maximum, float(scores[j]));
            }
            if (std::isnan(maximum) || maximum == INFINITY) return false;
            ctx.live[row] = std::isfinite(maximum);
            if (ctx.live[row]) {
                const auto offset = vdupq_n_f16(maximum);
                const auto floor = vdupq_n_f16(-32);
                for (int j = 0; j < aligned; j += 8) {
                    vst1q_f16(score + j, vmaxq_f16(vsubq_f16(vld1q_f16(score + j), offset), floor));
                }
                for (int j = aligned; j < used_keys; ++j) scores[j] = static_cast<_Float16>(std::max(float(scores[j]) - maximum, -32.0f));
            } else {
                std::fill(scores, scores + used_keys, -32.0f);
            }
            std::fill(scores + used_keys, scores + padded_keys, -32.0f);
        }
    }
    if (ctx.exp && rknpu_f16_exp_matmul_supported()) {
        if (rknpu_f16_exp_batch_matmul(ctx.exp, ctx.scores.data(), ctx.av, rows, padded_keys, dv, hk, v_ptr, av_ptr)) {
            return false;
        }
    } else {
        ctx.exponent.resize(ctx.scores.size());
        const int exp_status = ctx.exp ?
                rknpu_f16_exp_batch_run(ctx.exp, ctx.scores.data(), ctx.exponent.data(), ctx.exponent.size()) :
                rknpu_activate_f16(ctx.fd, RKNPU_ACT_EXP, ctx.scores.data(), ctx.exponent.data(), ctx.exponent.size());
        if (exp_status) return false;
        const void * p_ptr[hk];
        for (int h = 0; h < hk; ++h) {
            p_ptr[h] = ctx.exponent.data() + h * rows * padded_keys;
        }
        if (rknpu_f16_matmul_batch_run(ctx.av, rows, padded_keys, dv, hk, p_ptr, v_ptr, av_ptr)) return false;
    }
    return true;
}

static bool rknpu_flash_merge(rknpu_flash_context & ctx, const std::vector<_Float16> & block_maxima,
        std::vector<_Float16> & running_maxima, std::vector<_Float16> & running_values, std::vector<uint8_t> & live) {
    const int rows = ctx.live.size();
    const int elements = ctx.av_results.size();
    const int fd = ctx.fd;
    std::vector<_Float16> prev(rows), next(rows), maxima(rows), prev_scale(rows), next_scale(rows);
    for (int row = 0; row < rows; ++row) {
        prev[row] = live[row] ? running_maxima[row] : block_maxima[row];
        next[row] = ctx.live[row] ? block_maxima[row] : prev[row];
    }
    if (rknpu_max_f16(fd, prev.data(), next.data(), maxima.data(), rows) ||
            rknpu_sub_f16(fd, prev.data(), maxima.data(), prev_scale.data(), rows) ||
            rknpu_sub_f16(fd, next.data(), maxima.data(), next_scale.data(), rows) ||
            rknpu_activate_f16(fd, RKNPU_ACT_EXP, prev_scale.data(), prev_scale.data(), rows) ||
            rknpu_activate_f16(fd, RKNPU_ACT_EXP, next_scale.data(), next_scale.data(), rows)) {
        return false;
    }
    // Scale the block sums by 1/128 to keep the full denominator in FP16 range.
    const std::vector<_Float16> block_scale(rows, static_cast<_Float16>(0.0078125f));
    if (rknpu_mul_f16(fd, next_scale.data(), block_scale.data(), next_scale.data(), rows)) {
        return false;
    }
    std::vector<_Float16> a(elements), b(elements);
    for (int row = 0; row < rows; ++row) {
        std::fill_n(a.data() + row * flash_av_columns, flash_av_columns, live[row] ? prev_scale[row] : static_cast<_Float16>(0));
        std::fill_n(b.data() + row * flash_av_columns, flash_av_columns, ctx.live[row] ? next_scale[row] : static_cast<_Float16>(0));
        live[row] |= ctx.live[row];
    }
    running_maxima.swap(maxima);
    return rknpu_mul_f16(fd, running_values.data(), a.data(), running_values.data(), elements) == 0 &&
           rknpu_mul_f16(fd, ctx.av_results.data(), b.data(), ctx.av_results.data(), elements) == 0 &&
           rknpu_add_f16(fd, running_values.data(), ctx.av_results.data(), running_values.data(), elements) == 0;
}

static bool rknpu_flash_attn_tile(rknpu_flash_context & ctx, ggml_tensor * op, int start, int tokens) {
    const auto * q = op->src[0];
    const auto * k = op->src[1];
    const auto * mask = op->src[3];
    constexpr int d = flash_head_size, hq = flash_q_heads, dv = flash_av_columns;
    const int cache_rows = k->ne[1];
    const auto * mask_data = static_cast<const _Float16 *>(mask->data) + start * cache_rows;
    // A live key can lie beyond the sparse attention hint. Trim only the fully masked tail.
    int used_keys = 1;
    for (int token = 0; token < tokens && used_keys < cache_rows; ++token) {
        const auto * mask_row = mask_data + token * cache_rows;
        for (int key = cache_rows - 1; key >= used_keys; --key) {
            if (float(mask_row[key]) != -INFINITY) {
                used_keys = key + 1;
                break;
            }
        }
    }
    const float scale = ggml_get_op_params_f32(op, 0);
    const bool extended = rknpu_extended_flash_attn();
    if (ctx.fd < 0) {
        ctx.fd = rknpu_device_open();
        if (ctx.fd < 0) return false;
    }
    if (!ctx.qk && !ctx.av) {
        ctx.qk = rknpu_f16_matmul_batch_create(ctx.fd);
        ctx.av = rknpu_f16_matmul_batch_create(ctx.fd);
        ctx.exp = rknpu_f16_exp_batch_create(ctx.fd);
    }
    if (!ctx.qk || !ctx.av) return false;
    ctx.queries.resize(hq * tokens * d);
    for (int h = 0; h < hq; ++h) {
        for (int t = 0; t < tokens; ++t) {
            const auto * src = reinterpret_cast<const float *>(rknpu_flash_row(q, h, start + t));
            auto * dest = ctx.queries.data() + (h * tokens + t) * d;
            if (extended) {
                std::copy_n(src, d, dest);
            } else {
                for (int i = 0; i < d; ++i) dest[i] = static_cast<_Float16>(src[i] * scale);
            }
        }
    }
    if (extended) {
        const std::vector<_Float16> scales(ctx.queries.size(), static_cast<_Float16>(scale));
        if (rknpu_mul_f16(ctx.fd, ctx.queries.data(), scales.data(), ctx.queries.data(), ctx.queries.size())) {
            return false;
        }
    }
    int key_tile = flash_key_tile;
    if (extended) {
        rknpu_matmul_tile tile;
        const int rows = tokens * (hq / flash_kv_heads);
        while (rknpu_plan_cube_matmul(rows, key_tile, dv, RKNPU_TYPE_F16, RKNPU_TYPE_F16, tile) < 0 || tile.k < key_tile) {
            key_tile /= 2;
            if (key_tile < 32) {
                return false;
            }
        }
    }
    const bool tiled_keys = extended && used_keys > key_tile;
    std::vector<_Float16> block_maxima;
    if (tiled_keys) {
        std::vector<_Float16> running_maxima(hq * tokens), running_values(hq * tokens * dv);
        std::vector<uint8_t> live(hq * tokens);
        for (int offset = 0; offset < used_keys; offset += key_tile) {
            const int keys = std::min(key_tile, used_keys - offset);
            if (!rknpu_flash_attn_block(ctx, k, op->src[2], mask_data + offset, tokens, offset, keys, true, block_maxima) ||
                    !rknpu_flash_merge(ctx, block_maxima, running_maxima, running_values, live)) {
                return false;
            }
        }
        ctx.av_results.swap(running_values);
        ctx.live.swap(live);
    } else if (!rknpu_flash_attn_block(ctx, k, op->src[2], mask_data, tokens, 0, used_keys, extended, block_maxima)) {
        return false;
    }
    if (extended) {
        std::vector<_Float16> denominator(hq * tokens), inverse;
        std::vector<_Float16> denom_scale(hq * tokens, 1);
        for (int row = 0; row < hq * tokens; ++row) {
            const auto value = ctx.av_results[row * dv + d];
            if (ctx.live[row] && !(float(value) >= (tiled_keys ? 0.0077f : 0.99f) && float(value) <= 2048.0f)) {
                return false;
            }
            denominator[row] = ctx.live[row] ? value : static_cast<_Float16>(1);
            if (tiled_keys && ctx.live[row] && value < 1) {
                denom_scale[row] = 128;
            }
        }
        if ((tiled_keys && rknpu_mul_f16(ctx.fd, denominator.data(), denom_scale.data(), denominator.data(), denominator.size())) ||
                !rknpu_flash_reciprocal(ctx.fd, denominator, inverse) ||
                (tiled_keys && rknpu_mul_f16(ctx.fd, inverse.data(), denom_scale.data(), inverse.data(), inverse.size()))) {
            return false;
        }
        std::vector<_Float16> values(hq * tokens * d), scales(values.size());
        for (int h = 0; h < hq; ++h) {
            for (int t = 0; t < tokens; ++t) {
                const int row = h * tokens + t;
                const int offset = (t * hq + h) * d;
                std::copy_n(ctx.av_results.data() + row * dv, d, values.data() + offset);
                std::fill_n(scales.data() + offset, d, ctx.live[row] ? inverse[row] : static_cast<_Float16>(0));
            }
        }
        if (rknpu_mul_f16(ctx.fd, values.data(), scales.data(), values.data(), values.size())) {
            return false;
        }
        std::copy(values.begin(), values.end(), static_cast<float *>(op->data) + start * hq * d);
        return true;
    }
    for (int h = 0; h < hq; ++h) {
        for (int t = 0; t < tokens; ++t) {
            const int row = h * tokens + t;
            const auto * src = ctx.av_results.data() + row * dv;
            auto * dest = static_cast<float *>(op->data) + ((start + t) * hq + h) * d;
            const float denominator = src[d];
            if (ctx.live[row] && (!(denominator > 0.0f) || !std::isfinite(denominator))) {
                return false;
            }
            const float inverse = ctx.live[row] ? 1.0f / denominator : 0.0f;
            for (int i = 0; i < d; ++i) dest[i] = float(src[i]) * inverse;
        }
    }
    return true;
}

bool rknpu_flash_attn(rknpu_flash_context & ctx, ggml_tensor * op) {
    if (!rknpu_flash_attn_fp16()) {
        if (ctx.fd < 0) ctx.fd = rknpu_device_open();
        if (ctx.fd < 0) return false;
        if (!ctx.integer_math) ctx.integer_math = std::make_unique<rknpu_i32_math>(ctx.fd);
        return rknpu_flash_attn_i8(*ctx.integer_math, op);
    }
    constexpr int tile = 64;
    const int tokens = op->src[0]->ne[1];
    for (int start = 0; start < tokens; start += tile) {
        if (!rknpu_flash_attn_tile(ctx, op, start, std::min(tile, tokens - start))) {
            return false;
        }
    }
    return true;
}
