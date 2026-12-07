#include "kv_cache.h"
#include "rknpu-impl.h"

#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <arm_neon.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

static const ggml_tensor * rknpu_kv_root(const ggml_tensor * tensor) {
    return tensor->view_src ? tensor->view_src : tensor;
}

bool rknpu_kv_is_packed(const ggml_tensor * tensor) {
    if (!tensor) return false;
    const auto * root = rknpu_kv_root(tensor);
    return root->buffer && root->buffer->iface.get_tensor == rknpu_kv_buffer_get;
}

bool rknpu_kv_can_pack(const ggml_tensor * tensor) {
    using page = rknpu_kv_page;
    const char * fp16 = std::getenv("GGML_RKNPU_FLASH_ATTN_FP16");
    const char * packed = std::getenv("GGML_RKNPU_KV_PACKED");
    return !tensor->view_src && tensor->type == GGML_TYPE_Q8_0 && tensor->ne[0] == page::heads * page::width &&
           tensor->ne[1] > 32768 && tensor->ne[1] <= 131072 && tensor->ne[1] % page::rows == 0 &&
           tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
           (!fp16 || std::strcmp(fp16, "1") != 0) && (!packed || std::strcmp(packed, "0") != 0) &&
           (std::strncmp(tensor->name, "cache_k_l", 9) == 0 || std::strncmp(tensor->name, "cache_v_l", 9) == 0) &&
           rknpu_w8a8_enabled() && rknpu_chain_enabled() && !std::getenv("GGML_RKNPU_TENSOR");
}

bool rknpu_kv_is_value(const ggml_tensor * tensor) {
    return std::strncmp(rknpu_kv_root(tensor)->name, "cache_v_l", 9) == 0;
}

const rknpu_kv_page * rknpu_kv_pages(const ggml_tensor * tensor) {
    return static_cast<const rknpu_kv_page *>(rknpu_kv_root(tensor)->data);
}

int rknpu_kv_first_row(const ggml_tensor * tensor) {
    return (static_cast<const char *>(tensor->data) - static_cast<const char *>(rknpu_kv_root(tensor)->data)) /
            rknpu_kv_page::row_bytes;
}

using kv_page = rknpu_kv_page;
using kv_row = std::array<block_q8_0, kv_page::blocks>;

static size_t kv_weight_offset(bool value, int row, int channel) {
    const int column = value ? channel : row;
    const int input = value ? row : channel;
    const int width = value ? kv_page::rows : kv_page::width;
    return (column / QK8_0) * QK8_0 * width + (input / QK8_0) * QK8_0 * QK8_0 +
           (column % QK8_0) * QK8_0 + input % QK8_0;
}

static kv_row kv_read_row(const kv_page & page, bool value, int row) {
    constexpr int blocks_per_head = kv_page::width / QK8_0;
    kv_row result;
    for (int head = 0; head < kv_page::heads; ++head) {
        for (int block = 0; block < blocks_per_head; ++block) {
            auto & out = result[head * blocks_per_head + block];
            const int channel = block * QK8_0;
            if (value) {
                for (int i = 0; i < QK8_0; ++i) {
                    out.qs[i] = page.codes[head][kv_weight_offset(true, row, channel + i)];
                }
            } else {
                std::memcpy(out.qs, page.codes[head] + kv_weight_offset(false, row, channel), QK8_0);
            }
            out.d = std::any_of(out.qs, out.qs + QK8_0, [](int8_t x) { return x != 0; }) ? page.scales[head] : 0;
        }
    }
    return result;
}

static void kv_decode_row(const kv_row & codes, float * output) {
    for (const auto & block : codes) {
        const float scale = ggml_fp16_to_fp32(block.d);
        for (int i = 0; i < QK8_0; ++i) output[i] = std::isfinite(scale) ? scale * block.qs[i] : 0.0f;
        output += QK8_0;
    }
}

struct kv_update {
    int row;
    const float * values;
};

static ggml_fp16_t kv_scale_for_peak(float peak) {
    if (!(peak > 0)) return 0;
    // Round upward so the scale covers the largest value even after conversion to FP16.
    const float scale = std::min(peak / 127.0f, 65504.0f);
    const auto rounded = ggml_fp32_to_fp16(scale);
    return rounded + (ggml_fp16_to_fp32(rounded) < scale);
}

static int8_t kv_quantize(float value, float inverse) {
    return int8_t(std::round(std::clamp(value * inverse, -127.0f, 127.0f)));
}

static void kv_requantize(int8_t * codes, float ratio) {
    const auto convert = [ratio](int32x4_t lanes) {
        return vmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(vcvtq_f32_s32(lanes), ratio)));
    };
    for (int i = 0; i < kv_page::weight_bytes; i += 8) {
        const auto values = vmovl_s8(vld1_s8(codes + i));
        const auto lo = convert(vmovl_s16(vget_low_s16(values)));
        const auto hi = convert(vmovl_high_s16(values));
        vst1_s8(codes + i, vqmovn_s16(vcombine_s16(lo, hi)));
    }
}

static void kv_update_page(kv_page & page, bool value, const kv_update * begin, const kv_update * end) {
    for (int head = 0; head < kv_page::heads; ++head) {
        float peak = 0;
        for (auto * update = begin; update != end; ++update) {
            const auto * input = update->values + head * kv_page::width;
            for (int channel = 0; channel < kv_page::width; ++channel) {
                peak = std::max(peak, std::abs(input[channel]));
            }
        }
        const auto required = kv_scale_for_peak(peak);
        if (required > page.scales[head]) {
            if (page.scales[head]) {
                kv_requantize(page.codes[head], ggml_fp16_to_fp32(page.scales[head]) / ggml_fp16_to_fp32(required));
            }
            page.scales[head] = required;
        }
        const float scale = ggml_fp16_to_fp32(page.scales[head]);
        const float inverse = scale > 0 ? 1.0f / scale : 0.0f;
        for (auto * update = begin; update != end; ++update) {
            const auto * input = update->values + head * kv_page::width;
            const int row = update->row % kv_page::rows;
            for (int channel = 0; channel < kv_page::width; ++channel) {
                page.codes[head][kv_weight_offset(value, row, channel)] = kv_quantize(input[channel], inverse);
            }
        }
    }
}

static size_t kv_logical_offset(const ggml_tensor * tensor, size_t offset, size_t size) {
    const auto * root = rknpu_kv_root(tensor);
    const size_t start = static_cast<const char *>(tensor->data) - static_cast<const char *>(root->data) + offset;
    GGML_ASSERT(start <= ggml_nbytes(root) && size <= ggml_nbytes(root) - start);
    return start;
}

void rknpu_kv_get(const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    const auto * pages = rknpu_kv_pages(tensor);
    const bool value = rknpu_kv_is_value(tensor);
    auto * output = static_cast<uint8_t *>(data);
    size_t start = kv_logical_offset(tensor, offset, size);
    while (size) {
        const int row = start / kv_page::row_bytes;
        const size_t intra = start % kv_page::row_bytes;
        const size_t bytes = std::min(size, kv_page::row_bytes - intra);
        const auto result = kv_read_row(pages[row / kv_page::rows], value, row % kv_page::rows);
        std::memcpy(output, reinterpret_cast<const uint8_t *>(result.data()) + intra, bytes);
        output += bytes;
        start += bytes;
        size -= bytes;
    }
}

void rknpu_kv_buffer_get(ggml_backend_buffer_t, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    rknpu_kv_get(tensor, data, offset, size);
}

static void kv_import(ggml_tensor * tensor, const uint8_t * input, uint8_t fill, size_t offset, size_t size) {
    constexpr size_t page_bytes = sizeof(kv_page);
    constexpr int columns = kv_page::heads * kv_page::width;
    auto * pages = const_cast<kv_page *>(rknpu_kv_pages(tensor));
    const bool value = rknpu_kv_is_value(tensor);
    size_t start = kv_logical_offset(tensor, offset, size);
    if (!size) return;
    std::vector<float> decoded(kv_page::rows * columns);
    std::array<kv_update, kv_page::rows> updates;
    while (size) {
        const size_t intra_page = start % page_bytes;
        const size_t bytes = std::min(size, page_bytes - intra_page);
        auto & page = pages[start / page_bytes];
        if (bytes == page_bytes) {
            // A full snapshot page replaces both values and scales.
            std::memset(&page, 0, sizeof(page));
        }
        int count = 0;
        for (size_t at = intra_page; at < intra_page + bytes;) {
            const int row = at / kv_page::row_bytes;
            const size_t intra_row = at % kv_page::row_bytes;
            const size_t length = std::min(intra_page + bytes - at, kv_page::row_bytes - intra_row);
            kv_row codes;
            if (length != sizeof(codes)) codes = kv_read_row(page, value, row);
            auto * dest = reinterpret_cast<uint8_t *>(codes.data()) + intra_row;
            if (input) {
                std::memcpy(dest, input, length);
                input += length;
            } else {
                std::memset(dest, fill, length);
            }
            auto * values = decoded.data() + count * columns;
            kv_decode_row(codes, values);
            updates[count++] = {row, values};
            at += length;
        }
        kv_update_page(page, value, updates.data(), updates.data() + count);
        start += bytes;
        size -= bytes;
    }
}

void rknpu_kv_set(ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    kv_import(tensor, static_cast<const uint8_t *>(data), 0, offset, size);
}

void rknpu_kv_memset(ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    kv_import(tensor, nullptr, value, offset, size);
}

bool rknpu_supports_kv_write(const ggml_tensor * op) {
    using page = rknpu_kv_page;
    if (!rknpu_kv_is_packed(op) || !op->src[0] || op->ne[0] != page::heads * page::width ||
            !ggml_is_matrix(op) || !ggml_is_contiguous(op)) return false;
    const auto * src = op->src[0];
    if (op->op == GGML_OP_CPY) {
        return ggml_is_contiguous(src) && ggml_nelements(src) == ggml_nelements(op) &&
               (src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_Q8_0);
    }
    const auto * indices = op->src[1];
    return op->op == GGML_OP_SET_ROWS && src->type == GGML_TYPE_F32 && ggml_is_matrix(src) &&
           ggml_is_contiguous_rows(src) && src->ne[0] == op->ne[0] && indices &&
           ggml_is_contiguous(indices) && ggml_is_vector(indices) &&
           (indices->type == GGML_TYPE_I64 || indices->type == GGML_TYPE_I32) && indices->ne[0] == src->ne[1];
}

bool rknpu_kv_write(ggml_tensor * op) {
    constexpr int columns = kv_page::heads * kv_page::width;
    const auto * src = op->src[0];
    const auto * indices = op->op == GGML_OP_SET_ROWS ? op->src[1] : nullptr;
    const int64_t rows = indices ? src->ne[1] : op->ne[1];
    if (src->type == GGML_TYPE_Q8_0) {
        std::vector<uint8_t> codes(std::min<int64_t>(rows, kv_page::rows) * kv_page::row_bytes);
        for (int64_t first = 0; first < rows; first += kv_page::rows) {
            const size_t offset = first * kv_page::row_bytes;
            const size_t bytes = std::min<int64_t>(rows - first, kv_page::rows) * kv_page::row_bytes;
            ggml_backend_tensor_get(src, codes.data(), offset, bytes);
            rknpu_kv_set(op, codes.data(), offset, bytes);
        }
        return true;
    }
    const int row_offset = rknpu_kv_first_row(op);
    const size_t stride = indices ? src->nb[1] : columns * sizeof(float);
    std::vector<kv_update> updates;
    updates.reserve(rows);
    for (int64_t i = 0; i < rows; ++i) {
        int64_t row = i;
        if (indices) {
            row = indices->type == GGML_TYPE_I64 ? static_cast<const int64_t *>(indices->data)[i] :
                                                  static_cast<const int32_t *>(indices->data)[i];
            if (row < 0 || row >= op->ne[1]) return false;
        }
        const auto * values = reinterpret_cast<const float *>(static_cast<const char *>(src->data) + i * stride);
        if (!std::all_of(values, values + columns, [](float v) { return std::isfinite(v); })) return false;
        updates.push_back({int(row) + row_offset, values});
    }
    std::stable_sort(updates.begin(), updates.end(), [](const kv_update & a, const kv_update & b) { return a.row < b.row; });
    auto * pages = const_cast<kv_page *>(rknpu_kv_pages(op));
    const bool value = rknpu_kv_is_value(op);
    for (size_t i = 0; i < updates.size();) {
        const int page = updates[i].row / kv_page::rows;
        size_t end = i + 1;
        while (end < updates.size() && updates[end].row / kv_page::rows == page) ++end;
        kv_update_page(pages[page], value, updates.data() + i, updates.data() + end);
        i = end;
    }
    return true;
}
