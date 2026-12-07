#include "rknpu-impl.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-quants.h"
#include "int32_ew.h"
#include "rknpu-worker.h"

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

static constexpr int rknpu_max_dim = 16384;
static constexpr int rknpu_min_weight_elements = 8 * 1024 * 1024;
static constexpr int rknpu_output_chunk = 12288;

void rknpu_fp16_weight_deleter::operator()(rknpu_f16_weights * weight) const {
    rknpu_f16_weights_free(stream, weight);
}

bool rknpu_w8a8_enabled() {
    const char * value = std::getenv("GGML_RKNPU_W8A8");
    return value && std::strcmp(value, "1") == 0;
}

bool rknpu_fp16_matmul_enabled() {
    const char * enabled = std::getenv("GGML_RKNPU_FP16_MATMUL");
    return enabled && std::strcmp(enabled, "1") == 0;
}

static bool rknpu_weight_name(const ggml_tensor * weight, const char * suffix) {
    const size_t length = std::strlen(weight->name);
    const size_t suffix_length = std::strlen(suffix);
    return length > suffix_length && std::strncmp(weight->name, "blk.", 4) == 0 &&
           std::strcmp(weight->name + length - suffix_length, suffix) == 0;
}

bool rknpu_attention_weight(const ggml_tensor * weight) {
    return rknpu_weight_name(weight, ".attn_q.weight") || rknpu_weight_name(weight, ".attn_k.weight") ||
           rknpu_weight_name(weight, ".attn_v.weight") || rknpu_weight_name(weight, ".attn_output.weight");
}

const rknpu_split_q8_0_weight * rknpu_buffer::split_attention_weight(const ggml_tensor * weight) {
    if (weight->type != GGML_TYPE_Q8_0 || weight->view_src || weight->op != GGML_OP_NONE ||
            !weight->data || !weight->buffer || weight->buffer->context != this ||
            !ggml_is_matrix(weight) || !ggml_is_contiguous(weight) ||
            weight->ne[0] <= 0 || weight->ne[0] > rknpu_max_dim || weight->ne[0] % QK8_0 ||
            weight->ne[1] <= 0 || weight->ne[1] > rknpu_max_dim ||
            !rknpu_attention_weight(weight)) {
        return nullptr;
    }
    const size_t elements = size_t(weight->ne[0]) * weight->ne[1];
    const auto found = attention_weights.find(weight->data);
    if (found != attention_weights.end() && found->second.codes.size() == elements) {
        return &found->second;
    }

    rknpu_split_q8_0_weight split;
    split.codes.resize(elements);
    split.scales.resize(elements / QK8_0);
    const auto * source = static_cast<const block_q8_0 *>(weight->data);
    for (size_t block = 0; block < split.scales.size(); ++block) {
        std::memcpy(split.codes.data() + block * QK8_0, source[block].qs, QK8_0);
        split.scales[block] = source[block].d;
    }
    return &attention_weights.insert_or_assign(weight->data, std::move(split)).first->second;
}

void rknpu_split_q8_0_weight::dequantize_row(int width, int column, float * row) const {
    const auto * values = codes.data() + size_t(column) * width;
    const auto * factors = scales.data() + size_t(column) * (width / QK8_0);
    for (int group = 0; group < width / QK8_0; ++group) {
        const float factor = ggml_fp16_to_fp32(factors[group]);
        for (int i = 0; i < QK8_0; ++i) {
            row[group * QK8_0 + i] = float(values[group * QK8_0 + i]) * factor;
        }
    }
}

bool rknpu_w8a8_down(const ggml_tensor * weight) {
    return rknpu_i8_decode_supported() && !std::getenv("GGML_RKNPU_TENSOR") &&
           rknpu_weight_name(weight, ".ffn_down.weight");
}

bool rknpu_w8a8_attention_output(const ggml_tensor * weight) {
    return !std::getenv("GGML_RKNPU_TENSOR") && rknpu_weight_name(weight, ".attn_output.weight");
}

bool rknpu_w8a8_output(const ggml_tensor * weight) {
    return rknpu_i8_decode_supported() && !std::getenv("GGML_RKNPU_TENSOR") &&
           std::strcmp(weight->name, "output.weight") == 0 &&
           weight->ne[0] <= 2048 && weight->ne[1] >= 4 * rknpu_output_chunk && weight->ne[1] <= 262144;
}

static rknpu_i8_ctx * rknpu_create_context() {
    return rknpu_i8_ctx_create_decode(3);
}

static rknpu_i8_weights * rknpu_pack_i8(rknpu_buffer & context, rknpu_i8_ctx * npu,
        int rows, int width, int columns, const int8_t * codes) {
    auto * packed = rknpu_i8_weights_pack(npu, rows, width, columns, codes);
    while (!packed && context.reclaim_prefill_weights()) {
        packed = rknpu_i8_weights_pack(npu, rows, width, columns, codes);
    }
    return packed;
}

bool rknpu_supports_mul_mat(ggml_backend_buffer_type_t buft, const ggml_tensor * op) {
    const ggml_tensor * weight = op->src[0];
    const ggml_tensor * input = op->src[1];
    const char * tensor_name = std::getenv("GGML_RKNPU_TENSOR");
    if (rknpu_fp16_matmul_enabled()) {
        const bool native = weight->type == GGML_TYPE_F16;
        return (native || weight->type == GGML_TYPE_Q8_0) && !weight->view_src &&
               weight->buffer && ggml_backend_buffer_get_type(weight->buffer) == buft &&
               ggml_is_matrix(weight) && ggml_is_contiguous(weight) &&
               weight->ne[0] > 0 && weight->ne[0] <= 6144 && weight->ne[0] % QK8_0 == 0 &&
               weight->ne[1] > 0 && weight->ne[1] <= 131072 && weight->ne[1] % 16 == 0 &&
               (input->type == GGML_TYPE_F32 || (native && input->type == GGML_TYPE_F16)) &&
               ggml_is_matrix(input) && ggml_is_contiguous(input) &&
               input->ne[1] > 0 && input->ne[1] <= 512 &&
               (op->type == GGML_TYPE_F32 || (native && op->type == GGML_TYPE_F16)) && ggml_is_contiguous(op) &&
               (!weight->data || ggml_backend_buffer_get_usage(weight->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    const bool w8a8 = rknpu_w8a8_enabled();
    const bool output = w8a8 && rknpu_w8a8_output(weight);
    const bool prefill = w8a8 && !tensor_name && input->ne[1] > 1 && input->ne[1] <= 512;
    const bool projection = w8a8 && (rknpu_w8a8_down(weight) || rknpu_w8a8_attention_output(weight) ||
        rknpu_weight_name(weight, ".attn_q.weight") || rknpu_weight_name(weight, ".attn_k.weight") ||
        rknpu_weight_name(weight, ".attn_v.weight"));
    return weight->type == GGML_TYPE_Q8_0 && weight->view_src == nullptr &&
           weight->buffer && ggml_backend_buffer_get_type(weight->buffer) == buft &&
           ggml_is_matrix(weight) && ggml_is_contiguous(weight) &&
           weight->ne[0] > 0 && weight->ne[0] <= rknpu_max_dim && weight->ne[0] % QK8_0 == 0 &&
           weight->ne[1] > 0 && (weight->ne[1] <= rknpu_max_dim || output) && weight->ne[1] % 32 == 0 &&
           (tensor_name ? std::strcmp(tensor_name, weight->name) == 0 :
               projection || output || (weight->ne[0] <= weight->ne[1] && weight->ne[0] * weight->ne[1] >= rknpu_min_weight_elements)) &&
           input->type == GGML_TYPE_F32 && ggml_is_matrix(input) && ggml_is_contiguous(input) &&
           op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) &&
           (weight->data == nullptr || ((input->ne[1] == 1 || prefill) &&
               ggml_backend_buffer_get_usage(weight->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS));
}

static bool rknpu_dequantize_weight(int fd, const ggml_tensor * weight, std::vector<_Float16> & output) {
    constexpr size_t block_tile = 32768;
    const auto * blocks = static_cast<const block_q8_0 *>(weight->data);
    const size_t groups = ggml_nelements(weight) / QK8_0;
    output.resize(groups * QK8_0);
    std::vector<_Float16> codes(block_tile * QK8_0), scales(codes.size());
    for (size_t offset = 0; offset < groups; offset += block_tile) {
        const size_t count = std::min(block_tile, groups - offset);
        for (size_t group = 0; group < count; ++group) {
            const auto & source = blocks[offset + group];
            _Float16 scale;
            std::memcpy(&scale, &source.d, sizeof(scale));
            std::copy_n(source.qs, QK8_0, codes.data() + group * QK8_0);
            std::fill_n(scales.data() + group * QK8_0, QK8_0, scale);
        }
        if (rknpu_mul_f16(fd, codes.data(), scales.data(), output.data() + offset * QK8_0, count * QK8_0)) {
            return false;
        }
    }
    return true;
}

static void rknpu_pack_fp16_weight(rknpu_buffer & context, const ggml_tensor * weight, rknpu_fp16_weight & packed,
        int row_tile, int column_tile) {
    const char * setting = std::getenv("GGML_RKNPU_FP16_RESIDENT_MIB");
    const long mib = setting ? std::strtol(setting, nullptr, 10) : 0;
    if (mib <= 0 || !rknpu_f16_prepack_supported()) {
        return;
    }
    constexpr size_t bytes_per_mib = 1024 * 1024;
    const size_t budget = static_cast<size_t>(std::min(mib, 4096L)) * bytes_per_mib;
    const int width = weight->ne[0], columns = weight->ne[1];
    const bool output = columns >= 65536;
    // Reserve space for the vocabulary projection, which runs after the layer weights.
    const size_t reserve = output || context.fp16_output_resident ? 0 : std::min(budget / 3, 544 * bytes_per_mib);
    if (context.fp16_resident_bytes >= budget - reserve) {
        return;
    }
    const size_t available = budget - reserve - context.fp16_resident_bytes;
    if (packed.dense.size() > available / sizeof(_Float16)) {
        return;
    }

    auto remaining = available;
    packed.resident.reserve((columns + column_tile - 1) / column_tile);
    for (int column = 0; column < columns; column += column_tile) {
        const int count = std::min(column_tile, columns - column);
        auto * chunk = rknpu_f16_weights_pack(context.fp16_stream, row_tile, width, count,
                packed.dense.data() + size_t(column) * width, &remaining);
        if (!chunk) {
            packed.resident.clear();
            return;
        }
        packed.resident.emplace_back(chunk, rknpu_fp16_weight_deleter{ context.fp16_stream });
    }
    context.fp16_resident_bytes += available - remaining;
    context.fp16_output_resident |= output;
    std::vector<_Float16>().swap(packed.dense);
    GGML_LOG_DEBUG("%s: packed %s into %zu bytes of resident RKNPU weights\n",
            __func__, weight->name, available - remaining);
}

static bool rknpu_mul_mat_native_fp16(int fd, ggml_tensor * op) {
    constexpr int row_tile = 16, column_tile = 4096;
    const auto * weight = op->src[0];
    const auto * input = op->src[1];
    const int width = weight->ne[0], columns = weight->ne[1], rows = input->ne[1];
    const bool fp16_input = input->type == GGML_TYPE_F16;
    const bool fp16_output = op->type == GGML_TYPE_F16;
    const auto output_type = fp16_output ? RKNPU_TYPE_F16 : RKNPU_TYPE_F32;
    const size_t output_element = ggml_type_size(op->type);
    std::vector<_Float16> activation(fp16_input && rows % 4 < 2 ? 0 : size_t(row_tile) * width);
    std::vector<float> result32(fp16_output ? 0 : size_t(row_tile) * std::min(columns, column_tile));
    std::vector<_Float16> result16(fp16_output ? size_t(row_tile) * std::min(columns, column_tile) : 0);
    // One row uses the vendor GEMV path. Pad other tail tiles to keep them in one call.
    for (int row = 0; row < rows; row += row_tile) {
        const int live = std::min(row_tile, rows - row);
        const int padded = live == 1 ? 1 : (live + 3) & ~3;
        const void * a = static_cast<const char *>(input->data) + size_t(row) * input->nb[1];
        if (!fp16_input) {
            std::copy_n(static_cast<const float *>(a), size_t(live) * width, activation.data());
        } else if (live != padded) {
            std::memcpy(activation.data(), a, size_t(live) * width * sizeof(_Float16));
        }
        if (!fp16_input || live != padded) {
            std::fill(activation.begin() + size_t(live) * width, activation.begin() + size_t(padded) * width, 0);
            a = activation.data();
        }
        for (int column = 0; column < columns; column += column_tile) {
            const int count = std::min(column_tile, columns - column);
            const auto * b = static_cast<const char *>(weight->data) + size_t(column) * weight->nb[1];
            void * c = fp16_output ? static_cast<void *>(result16.data()) : result32.data();
            if (rknpu_matmul_f16_precise(fd, padded, width, count, a, b, c, output_type)) return false;
            for (int i = 0; i < live; ++i) {
                auto * dst = static_cast<char *>(op->data) + (size_t(row + i) * columns + column) * output_element;
                std::memcpy(dst, static_cast<const char *>(c) + size_t(i) * count * output_element, count * output_element);
            }
        }
    }
    return true;
}

bool rknpu_mul_mat_fp16(int fd, ggml_tensor * op) {
    if (op->src[0]->type == GGML_TYPE_F16) return rknpu_mul_mat_native_fp16(fd, op);
    if (!rknpu_f16_stream_supported()) {
        GGML_LOG_ERROR("%s: NPU FP16 K accumulation support is required\n", __func__);
        return false;
    }
    if (!rknpu_f16_k_accumulation_enabled()) {
        GGML_LOG_ERROR("%s: GGML_RKNPU_FP16_MATMUL requires NPU K accumulation\n", __func__);
        return false;
    }
    const auto * weight = op->src[0];
    auto & context = *static_cast<rknpu_buffer *>(weight->buffer->context);
    const std::lock_guard<std::mutex> lock(context.mutex);
    if (!context.fp16_stream) {
        context.fp16_stream = rknpu_f16_stream_create(3);
        if (!context.fp16_stream) {
            return false;
        }
    }
    constexpr int row_tile = 16, column_tile = 4096;
    auto packed = context.fp16_weights.find(weight->data);
    if (packed == context.fp16_weights.end()) {
        rknpu_fp16_weight values;
        if (!rknpu_dequantize_weight(fd, weight, values.dense)) {
            return false;
        }
        packed = context.fp16_weights.emplace(weight->data, std::move(values)).first;
        rknpu_pack_fp16_weight(context, weight, packed->second, row_tile, column_tile);
    }
    const auto & weights = packed->second;

    const auto * input = static_cast<const float *>(op->src[1]->data);
    auto * output = static_cast<float *>(op->data);
    const int width = weight->ne[0], columns = weight->ne[1], rows = op->ne[1];
    const int padded_rows = std::min(row_tile, (rows + 3) & ~3);
    std::vector<_Float16> a(static_cast<size_t>(padded_rows) * width);
    std::vector<_Float16> c(static_cast<size_t>(padded_rows) * std::min(columns, column_tile));
    for (int row = 0; row < rows; row += padded_rows) {
        const int live = std::min(padded_rows, rows - row);
        std::copy_n(input + row * width, live * width, a.data());
        std::fill(a.begin() + live * width, a.end(), 0);
        for (int column = 0; column < columns; column += column_tile) {
            const int count = std::min(column_tile, columns - column);
            const int status = weights.resident.empty() ?
                rknpu_matmul_f16_stream(context.fp16_stream, padded_rows, width, count, a.data(),
                        weights.dense.data() + size_t(column) * width, c.data()) :
                rknpu_matmul_f16_prepacked(context.fp16_stream, padded_rows, width, count, a.data(),
                        c.data(), weights.resident[column / column_tile].get());
            if (status) {
                return false;
            }
            for (int i = 0; i < live; ++i) {
                std::copy_n(c.data() + i * count, count, output + size_t(row + i) * columns + column);
            }
        }
    }
    return true;
}

static bool rknpu_mul_mat_groupwise(ggml_tensor * const * ops, int count, _Float16 * rope_input) {
    const ggml_tensor * weight = ops[0]->src[0];
    const ggml_tensor * input = ops[0]->src[1];
    auto & context = *static_cast<rknpu_buffer *>(weight->buffer->context);
    std::lock_guard<std::mutex> lock(context.mutex);
    const int width = weight->ne[0];
    const int groups = width / QK8_0;
    int columns = ops[0]->ne[0];
    std::array<const void *, 2> extra = {};
    for (int i = 1; i < count; ++i) {
        columns += ops[i]->ne[0];
        extra[i - 1] = ops[i]->src[0]->data;
    }

    auto found = context.weights.find(weight->data);
    if (found != context.weights.end() && found->second.extra != extra) {
        rknpu_i8_weights_free(context.npu, found->second.weight.packed);
        context.weights.erase(found);
        found = context.weights.end();
    }
    if (found == context.weights.end()) {
        if (!context.npu) {
            context.npu = rknpu_create_context();
            if (!context.npu) {
                GGML_LOG_ERROR("%s: cannot open RKNPU context\n", __func__);
                return false;
            }
        }
        std::vector<int8_t> codes(static_cast<size_t>(columns) * width);
        std::vector<float> scales(static_cast<size_t>(columns) * groups);
        int column = 0;
        for (int i = 0; i < count; ++i) {
            const auto * blocks = static_cast<const block_q8_0 *>(ops[i]->src[0]->data);
            for (int n = 0; n < ops[i]->ne[0]; ++n, ++column) {
                auto * dest = codes.data() + size_t(column) * width;
                for (int group = 0; group < groups; ++group, ++blocks) {
                    std::memcpy(dest + group * QK8_0, blocks->qs, QK8_0);
                    scales[size_t(group) * columns + column] = ggml_fp16_to_fp32(blocks->d);
                }
            }
        }
        auto * packed = rknpu_i8_weights_pack_gw(context.npu, 1, width, columns, codes.data(), QK8_0);
        if (!packed) {
            GGML_LOG_ERROR("%s: cannot pack %s (%d x %d)\n", __func__, weight->name, width, columns);
            return false;
        }
        found = context.weights.emplace(weight->data, rknpu_grouped_weight{ extra, { packed, std::move(scales) } }).first;
        GGML_LOG_DEBUG("%s: packed %s once (%d x %d)\n", __func__, weight->name, width, columns);
    }

    std::vector<block_q8_0> blocks(groups);
    quantize_row_q8_0_ref(static_cast<const float *>(input->data), blocks.data(), width);
    std::vector<int8_t> codes(width);
    std::vector<float> scales(groups);
    for (int group = 0; group < groups; ++group) {
        std::memcpy(codes.data() + group * QK8_0, blocks[group].qs, QK8_0);
        scales[group] = ggml_fp16_to_fp32(blocks[group].d);
    }

    float * output = static_cast<float *>(ops[0]->data);
    if (count > 1) {
        context.groupwise_output.resize(columns);
        output = context.groupwise_output.data();
    }
    const auto & packed = found->second.weight;
    const int status = rknpu_matmul_i8_groupwise_transposed(context.npu, 1, width, columns,
            codes.data(), scales.data(), packed.scales.data(), output, packed.packed);
    if (status != 0) {
        GGML_LOG_ERROR("%s: RKNPU submit failed for %s (%d)\n", __func__, weight->name, status);
        return false;
    }
    if (count > 1) {
        for (int i = 0; i < count; ++i) {
            std::copy_n(output, ops[i]->ne[0], static_cast<float *>(ops[i]->data));
            if (rope_input && i < 2) {
                std::copy_n(output, ops[i]->ne[0], rope_input);
                rope_input += ops[i]->ne[0];
            }
            output += ops[i]->ne[0];
        }
    }
    return true;
}

bool rknpu_mul_mat(ggml_tensor * op) {
    return rknpu_mul_mat_groupwise(&op, 1, nullptr);
}

bool rknpu_mul_mat_attention(ggml_tensor * const * ops, int count, _Float16 * rope_input) {
    if (count == 3 && rknpu_mul_mat_qkv(ops, rope_input)) {
        return true;
    }
    return rknpu_mul_mat_groupwise(ops, count, rope_input);
}

bool rknpu_is_attention_group(ggml_tensor * const * ops, int count) {
    if (count == 2) {
        return rknpu_weight_name(ops[0]->src[0], ".attn_v.weight") &&
               rknpu_weight_name(ops[1]->src[0], ".attn_k.weight");
    }
    return count == 3 &&
           rknpu_weight_name(ops[0]->src[0], ".attn_q.weight") &&
           rknpu_weight_name(ops[1]->src[0], ".attn_k.weight") &&
           rknpu_weight_name(ops[2]->src[0], ".attn_v.weight");
}

static bool rknpu_w8a8_groupable(ggml_backend_dev_t device, const ggml_tensor * first, const ggml_tensor * next, int columns) {
    return next->op == GGML_OP_MUL_MAT && next->src[1] == first->src[1] &&
           next->src[0]->buffer == first->src[0]->buffer && next->ne[0] <= rknpu_max_dim - columns &&
           !rknpu_w8a8_down(next->src[0]) && !rknpu_w8a8_attention_output(next->src[0]) &&
           ggml_backend_dev_supports_op(device, next);
}

void rknpu_reorder_projections(ggml_backend_dev_t device, ggml_cgraph * graph, bool before_split) {
    if (!rknpu_w8a8_enabled() || rknpu_fp16_matmul_enabled() || std::getenv("GGML_RKNPU_TENSOR")) {
        return;
    }

    auto ** nodes = ggml_graph_nodes(graph);
    const int n_nodes = ggml_graph_n_nodes(graph);
    for (int i = 0; i + 2 < n_nodes; ++i) {
        auto * v = nodes[i];
        auto * v_shape = nodes[i + 1];
        auto * k = nodes[i + 2];
        if (v->op != GGML_OP_MUL_MAT ||
                v_shape->op != GGML_OP_RESHAPE || v_shape->src[0] != v ||
                k->op != GGML_OP_MUL_MAT || k->buffer || k->src[0]->op != GGML_OP_NONE) {
            continue;
        }

        ggml_tensor * kv[] = { v, k };
        if (!rknpu_is_attention_group(kv, 2) || !ggml_backend_dev_supports_op(device, v) ||
                !rknpu_w8a8_groupable(device, v, k, v->ne[0])) {
            continue;
        }

        if (before_split && (!v->src[0]->buffer ||
                ggml_backend_buffer_get_type(v->src[0]->buffer) != ggml_backend_dev_buffer_type(device))) {
            continue;
        }

        // K does not read the V reshape.
        if (!before_split) {
            std::swap(nodes[i + 1], nodes[i + 2]);
        }
        if (i >= 3) {
            auto * q = nodes[i - 3];
            auto * q_shape = nodes[i - 2];
            auto * q_rope = nodes[i - 1];
            ggml_tensor * qkv[] = { q, k, v };
            if (q->op == GGML_OP_MUL_MAT &&
                    q_shape->op == GGML_OP_RESHAPE && q_shape->src[0] == q &&
                    q_rope->op == GGML_OP_ROPE && q_rope->src[0] == q_shape && !q_rope->view_src &&
                    !v->buffer && v->src[0]->op == GGML_OP_NONE &&
                    rknpu_is_attention_group(qkv, 3) && ggml_backend_dev_supports_op(device, q) &&
                    rknpu_w8a8_groupable(device, q, v, q->ne[0] + k->ne[0]) &&
                    (!before_split || q->src[0]->buffer == v->src[0]->buffer)) {
                // Schedule independent projections together before CPU RoPE.
                nodes[i - 2] = k;
                nodes[i - 1] = v;
                nodes[i] = q_shape;
                nodes[i + 1] = q_rope;
                nodes[i + 2] = v_shape;
            }
        }
        i += 2;
    }
}

int rknpu_w8a8_group(ggml_backend_dev_t device, ggml_cgraph * graph, int index, ggml_tensor * (&ops)[3]) {
    const ggml_tensor * first = ops[0];
    const int n_nodes = ggml_graph_n_nodes(graph);
    int columns = first->ne[0];
    int count = 1;
    for (; count < 3 && index + count < n_nodes; ++count) {
        auto * next = ggml_graph_node(graph, index + count);
        if (!rknpu_w8a8_groupable(device, first, next, columns)) {
            break;
        }
        ops[count] = next;
        columns += next->ne[0];
    }
    return count;
}

bool rknpu_quantize_row(const float * input, int8_t * codes, int width, float & scale) {
    float32x4_t vmax = vdupq_n_f32(0.0f);
    auto vmax1 = vmax, vmax2 = vmax, vmax3 = vmax;
    int i = 0;
    for (; i + 16 <= width; i += 16) {
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(input + i)));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(input + i + 4)));
        vmax2 = vmaxq_f32(vmax2, vabsq_f32(vld1q_f32(input + i + 8)));
        vmax3 = vmaxq_f32(vmax3, vabsq_f32(vld1q_f32(input + i + 12)));
    }
    vmax = vmaxq_f32(vmaxq_f32(vmax, vmax1), vmaxq_f32(vmax2, vmax3));
    for (; i + 4 <= width; i += 4) {
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(input + i)));
    }
    float maximum = vmaxvq_f32(vmax);
    for (; i < width; ++i) {
        maximum = std::max(maximum, std::fabs(input[i]));
        if (!std::isfinite(input[i])) return false;
    }
    if (!std::isfinite(maximum)) return false;
    scale = maximum / 127.0f;
    const double inverse = maximum > 0.0f ? 127.0 / maximum : 0.0;
    i = 0;
    for (; i + 8 <= width; i += 8) {
        const float32x4_t a = vld1q_f32(input + i);
        const float32x4_t b = vld1q_f32(input + i + 4);
        const int64x2_t a0 = vcvtaq_s64_f64(vmulq_n_f64(vcvt_f64_f32(vget_low_f32(a)), inverse));
        const int64x2_t a1 = vcvtaq_s64_f64(vmulq_n_f64(vcvt_high_f64_f32(a), inverse));
        const int64x2_t b0 = vcvtaq_s64_f64(vmulq_n_f64(vcvt_f64_f32(vget_low_f32(b)), inverse));
        const int64x2_t b1 = vcvtaq_s64_f64(vmulq_n_f64(vcvt_high_f64_f32(b), inverse));
        const int32x4_t al = vcombine_s32(vmovn_s64(a0), vmovn_s64(a1));
        const int32x4_t bl = vcombine_s32(vmovn_s64(b0), vmovn_s64(b1));
        vst1_s8(codes + i, vmovn_s16(vcombine_s16(vmovn_s32(al), vmovn_s32(bl))));
    }
    for (; i < width; ++i) {
        codes[i] = static_cast<int8_t>(std::round(input[i] * inverse));
    }
    return true;
}

static bool rknpu_quantize_activation(rknpu_buffer & context, const float * input, int width,
        int rows, float & scale, float & residual_scale) {
    context.activation.resize(rows * width);
    auto & activation = context.activation;
    if (!rknpu_quantize_row(input, activation.data(), width, scale)) {
        return false;
    }
    if (rows == 4) {
        // Use two of the four packed rows to keep the activation outliers from reducing precision.
        context.residual.resize(width);
        for (int k = 0; k < width; ++k) {
            context.residual[k] = input[k] - activation[k] * scale;
        }
        if (!rknpu_quantize_row(context.residual.data(), activation.data() + width, width, residual_scale)) {
            return false;
        }
        std::fill(activation.begin() + 2 * width, activation.end(), 0);
    }
    return true;
}

static bool rknpu_quantize_weights(const block_q8_0 * blocks, int width, int columns,
        float * row, int8_t * codes, float * scales) {
    const int groups = width / QK8_0;
    for (int column = 0; column < columns; ++column) {
        dequantize_row_q8_0(blocks + static_cast<size_t>(column) * groups, row, width);
        if (!rknpu_quantize_row(row, codes + static_cast<size_t>(column) * width, width, scales[column])) {
            return false;
        }
    }
    return true;
}

static void rknpu_hadamard(float * data, int width, int block) {
    for (int i = 0; i < width; ++i) {
        unsigned x = (unsigned) i * 0x9e3779b9u + 0xcde1483u;
        data[i] = ((x ^ (x >> 9) ^ (x >> 19)) & 1) ? data[i] : -data[i];
    }
    for (int part = 0; part < width; part += block) {
        for (int size = 1; size < block; size *= 2) {
            for (int start = part; start < part + block; start += 2 * size) {
                for (int i = start; i < start + size; ++i) {
                    const float a = data[i], b = data[i + size];
                    data[i] = a + b;
                    data[i + size] = a - b;
                }
            }
        }
    }
}

static bool rknpu_mul_mat_w4(ggml_tensor * const * ops, int count) {
    const char * config = std::getenv("GGML_RKNPU_W4A8");
    if (count != 2 || !config || std::strcmp(config, "1") != 0 || !rknpu_i4_decode_supported()) {
        return false;
    }
    const ggml_tensor * first = ops[0]->src[0];
    const ggml_tensor * second = ops[1]->src[0];
    if (first->ne[0] != 2048 || first->ne[1] != 6144 || second->ne[1] != 6144 ||
            !((rknpu_weight_name(first, ".ffn_up.weight") && rknpu_weight_name(second, ".ffn_gate.weight")) ||
              (rknpu_weight_name(first, ".ffn_gate.weight") && rknpu_weight_name(second, ".ffn_up.weight")))) {
        return false;
    }
    char * end = nullptr;
    const long layer = std::strtol(first->name + 4, &end, 10);
    if (layer < 0 || end == first->name + 4 || *end != '.' || layer % 3 != 0) {
        return false;
    }

    constexpr int block = 64;
    constexpr int width = 2048, columns = 12288, half_columns = columns / 2;
    constexpr int primary = 7, levels = 52;
    const auto * values = static_cast<const float *>(ops[0]->src[1]->data);
    std::array<float, width> row;
    std::copy(values, values + width, row.begin());
    rknpu_hadamard(row.data(), width, block);
    float max_activation = 0.0f;
    for (float v : row) {
        if (!std::isfinite(v)) return false;
        max_activation = std::max(max_activation, std::fabs(v));
    }
    const float scale = max_activation / levels;
    if (max_activation != 0.0f && !std::isnormal(scale)) {
        return false;
    }
    const float inv = max_activation ? levels / max_activation : 0.0f;
    std::array<int8_t, 4 * width> activation = {};
    int sum_high = 0, sum_low = 0;
    for (int k = 0; k < width; ++k) {
        const int q = std::clamp(static_cast<int>(std::round(row[k] * inv)), -levels, levels);
        const int high = (q + (q >= 0 ? primary / 2 : -primary / 2)) / primary;
        const int low = q - primary * high;
        activation[k] = high;
        activation[width + k] = low;
        sum_high += std::abs(high);
        sum_low += std::abs(low);
    }
    // Bound the absolute sum of each INT16 dot product.
    if (7 * std::max(sum_high, sum_low) > 32767) return false;

    auto & context = *static_cast<rknpu_buffer *>(first->buffer->context);
    std::lock_guard<std::mutex> lock(context.mutex);
    if (!context.tried_npu4) {
        context.npu4 = rknpu_i4_ctx_create_decode();
        context.tried_npu4 = true;
    }
    if (!context.npu4) return false;

    auto found = context.w4_weights.find(first->data);
    if (found != context.w4_weights.end() && found->second.second != second->data) {
        rknpu_i4_weights_free(context.npu4, found->second.packed);
        context.w4_weights.erase(found);
        found = context.w4_weights.end();
    }
    if (found == context.w4_weights.end()) {
        std::vector<int8_t> codes(static_cast<size_t>(columns) * width);
        std::vector<float> scales(columns);
        for (int n = 0; n < columns; ++n) {
            const auto * w = static_cast<const block_q8_0 *>(ops[n / half_columns]->src[0]->data);
            dequantize_row_q8_0(w + static_cast<size_t>(n % half_columns) * (width / QK8_0), row.data(), width);
            rknpu_hadamard(row.data(), width, block);
            float maximum = 0.0f;
            for (float v : row) {
                if (!std::isfinite(v)) return false;
                maximum = std::max(maximum, std::fabs(v));
            }
            float d = maximum / 7.0f;
            auto * packed_row = codes.data() + static_cast<size_t>(n) * width;
            for (int trial = 0; trial < 3; ++trial) {
                float sum_wq = 0.0f;
                int sum_q2 = 0;
                const float inverse = d ? 1.0f / d : 0.0f;
                for (int k = 0; k < width; ++k) {
                    const int q = std::clamp(static_cast<int>(std::round(row[k] * inverse)), -7, 7);
                    packed_row[k] = q;
                    sum_wq += row[k] * q;
                    sum_q2 += q * q;
                }
                if (sum_q2) d = sum_wq / sum_q2;
            }
            scales[n] = d / block;
        }
        auto * packed = rknpu_i4_weights_pack(context.npu4, 4, width, columns, codes.data());
        if (!packed) return false;
        found = context.w4_weights.emplace(first->data, rknpu_i4_weight{second->data, packed, std::move(scales)}).first;
    }
    const auto & cache = found->second;
    context.sums.resize(4 * columns);
    if (rknpu_matmul_i4_prepacked(context.npu4, 4, width, columns, activation.data(), context.sums.data(), cache.packed)) {
        return false;
    }
    for (int i = 0; i < 2; ++i) {
        auto * output = static_cast<float *>(ops[i]->data);
        for (int n = 0; n < half_columns; ++n) {
            const int offset = i * half_columns + n;
            output[n] = (primary * context.sums[offset] + context.sums[columns + offset]) * (scale * cache.scales[offset]);
        }
    }
    return true;
}

__attribute__((target("+dotprod")))
static void rknpu_residual_cpu_tile(const int8_t * weights, const int8_t * input, int width, int count, int32_t * output) {
    for (int n = 0; n < count; n += 4) {
        const auto * tile = weights + size_t(n) * width;
        auto a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
        auto b0 = a0, b1 = a0, b2 = a0, b3 = a0;
        for (int k = 0; k < width; k += 16) {
            const auto row0 = vld1q_s8(input + k);
            const auto row1 = vld1q_s8(input + width + k);
            const auto * codes = tile + 4 * k;
            const auto w0 = vld1q_s8(codes), w1 = vld1q_s8(codes + 16);
            const auto w2 = vld1q_s8(codes + 32), w3 = vld1q_s8(codes + 48);
            a0 = vdotq_laneq_s32(a0, w0, row0, 0);
            a1 = vdotq_laneq_s32(a1, w1, row0, 1);
            a2 = vdotq_laneq_s32(a2, w2, row0, 2);
            a3 = vdotq_laneq_s32(a3, w3, row0, 3);
            b0 = vdotq_laneq_s32(b0, w0, row1, 0);
            b1 = vdotq_laneq_s32(b1, w1, row1, 1);
            b2 = vdotq_laneq_s32(b2, w2, row1, 2);
            b3 = vdotq_laneq_s32(b3, w3, row1, 3);
        }
        vst1q_s32(output + 2 * n, vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3)));
        vst1q_s32(output + 2 * n + 4, vaddq_s32(vaddq_s32(b0, b1), vaddq_s32(b2, b3)));
    }
}

static bool rknpu_mul_mat_residual_decode(rknpu_buffer & context, const block_q8_0 * blocks, int width, int columns,
        float * output, float input_scale, float residual_scale) {
    constexpr int cores = 3, rows = 2;
    constexpr size_t command_words = 256;
    const int slice = GGML_PAD((columns + cores - 1) / cores, 32);
    if (!rknpu_submit_parallel_supported() ||
            width > 6144 || columns > rknpu_output_chunk || columns <= 2 * slice) return false;
    const int cpu_columns = width == 6144 && columns == 2048 ? 64 :
            width == 2048 && columns == rknpu_output_chunk ? 512 : 0;
    if (context.qkv_fd < 0) context.qkv_fd = rknpu_device_open();
    const int fd = context.qkv_fd;
    if (fd < 0) return false;
    auto & input = context.residual_input;
    auto & result = context.residual_output;
    const int input_alloc = rknpu_buffer_ensure(fd, &input, rows * 6144 + RKNPU_DMA_PADDING);
    const int output_alloc = rknpu_buffer_ensure(fd, &result, rows * rknpu_output_chunk * sizeof(int32_t) + RKNPU_DMA_PADDING);
    if (input_alloc != 0 || output_alloc != 0) context.residual_weights.clear();
    if (input_alloc < 0 || output_alloc < 0) return false;
    auto found = context.residual_weights.find(blocks);
    if (found == context.residual_weights.end()) {
        auto packed = std::make_unique<rknpu_qkv_weight>();
        packed->fd = fd;
        packed->scales.resize(columns);
        if (rknpu_buffer_alloc(fd, cores * command_words * sizeof(uint64_t), &packed->commands) ||
                rknpu_buffer_begin_cpu(fd, &packed->commands, 1, 0)) return false;
        std::vector<float> row(width);
        std::vector<int8_t> codes(size_t(columns) * width);
        if (!rknpu_quantize_weights(blocks, width, columns, row.data(), codes.data(), packed->scales.data())) return false;
        for (int core = 0; core < cores; ++core) {
            const int first = core * slice;
            const int channels = std::min(slice, columns - first);
            auto & buffer = packed->weights[core];
            const size_t bytes = size_t(channels) * width + RKNPU_DMA_PADDING;
            int allocated = rknpu_buffer_alloc(fd, bytes, &buffer);
            while (allocated && context.reclaim_prefill_weights()) {
                allocated = rknpu_buffer_alloc(fd, bytes, &buffer);
            }
            if (allocated || rknpu_buffer_begin_cpu(fd, &buffer, 1, 0)) return false;
            auto * dest = static_cast<int8_t *>(buffer.ptr);
            const int npu_columns = channels - cpu_columns;
            for (int n = 0; n < npu_columns; ++n) {
                for (int k = 0; k < width; k += 32) {
                    std::memcpy(dest + rknpu_weight_offset_i8(width, n + 1, k + 1),
                            codes.data() + size_t(first + n) * width + k, 32);
                }
            }
            auto * cpu_weights = dest + size_t(npu_columns) * width;
            for (int n = 0; n < cpu_columns; n += 4) {
                for (int k = 0; k < width; k += 4) {
                    for (int col = 0; col < 4; ++col) {
                        std::memcpy(cpu_weights + size_t(n) * width + 4 * k + 4 * col,
                                codes.data() + size_t(first + npu_columns + n + col) * width + k, 4);
                    }
                }
            }
            if (rknpu_buffer_end_cpu(fd, &buffer)) return false;
            rknpu_matmul_program params{};
            params.m = rows;
            params.k = width;
            params.n = npu_columns;
            params.input = { input.dma_address, RKNPU_TYPE_I8, RKNPU_LAYOUT_CUBE, 0 };
            params.weights = { buffer.dma_address, RKNPU_TYPE_I8, RKNPU_LAYOUT_PACKED_WEIGHTS, 0 };
            params.output = { result.dma_address + size_t(first) * rows * sizeof(int32_t), RKNPU_TYPE_I32, RKNPU_LAYOUT_CUBE, 0 };
            params.commands = { static_cast<uint64_t *>(packed->commands.ptr) + core * command_words, command_words, 0 };
            if (rknpu_encode_matmul(&params)) return false;
            packed->tasks[core] = {uint32_t(packed->commands.dma_address + core * command_words * sizeof(uint64_t)),
                    params.commands.word_count};
        }
        if (rknpu_buffer_end_cpu(fd, &packed->commands)) return false;
        found = context.residual_weights.emplace(blocks, std::move(packed)).first;
    }

    const auto & packed = *found->second;
    auto * activation = static_cast<int8_t *>(input.ptr);
    for (int k = 0; k < width; k += 16) {
        std::memcpy(activation + 2 * k, context.activation.data() + k, 16);
        std::memcpy(activation + 2 * k + 16, context.activation.data() + width + k, 16);
    }
    const rknpu_buffer_range upload{0, size_t(rows) * width}, download{0, size_t(rows) * columns * sizeof(int32_t)};
    if (rknpu_buffer_end_cpu_ranges(fd, &input, &upload, 1)) return false;
    if (cpu_columns) {
        context.sums.resize(rows * columns);
        for (int core = 0; core < cores; ++core) {
            auto & worker = context.prefill_workers[core];
            if (!worker) worker = std::make_shared<rknpu_cpu_worker>([core] { rknpu_pin_worker(core + 1, 0); });
        }
        try {
            for (int core = 0; core < cores; ++core) {
                context.prefill_workers[core]->submit([&, core] {
                    const int first = core * slice;
                    const int npu_columns = std::min(slice, columns - first) - cpu_columns;
                    rknpu_residual_cpu_tile(static_cast<const int8_t *>(packed.weights[core].ptr) + size_t(npu_columns) * width,
                            context.activation.data(), width, cpu_columns, context.sums.data() + rows * (first + npu_columns));
                });
            }
        } catch (...) {
            for (auto & worker : context.prefill_workers) worker->wait();
            throw;
        }
    }
    const bool submitted = rknpu_submit_parallel(fd, packed.tasks.data(), packed.tasks.size()) == 0;
    if (cpu_columns) {
        for (auto & worker : context.prefill_workers) worker->wait();
    }
    if (!submitted || rknpu_buffer_begin_cpu_ranges(fd, &result, &download, 1, 2000000000LL)) return false;
    const auto * sums = static_cast<const int32_t *>(result.ptr);
    for (int core = 0; core < cores; ++core) {
        const int first = core * slice;
        const int end = std::min(columns, first + slice);
        for (int n = first; n < end; n += 4) {
            const auto * values = (n < end - cpu_columns ? sums : context.sums.data()) + 2 * n;
            const auto a = vmulq_n_f32(vcvtq_f32_s32(vld1q_s32(values)), input_scale);
            const auto b = vmulq_n_f32(vcvtq_f32_s32(vld1q_s32(values + 4)), residual_scale);
            vst1q_f32(output + n, vmulq_f32(vaddq_f32(a, b), vld1q_f32(packed.scales.data() + n)));
        }
    }
    return true;
}

static bool rknpu_mul_mat_prefill_large(rknpu_buffer & context, ggml_tensor * const * ops, int op_count,
        int width, int columns, const std::array<const void *, 2> & extra,
        const std::array<float, 2> * decode_scales = nullptr);

bool rknpu_mul_mat_w8a8(ggml_tensor * const * ops, int count, bool residual) {
    if (rknpu_mul_mat_w4(ops, count)) return true;
    const ggml_tensor * weight = ops[0]->src[0];
    const auto * input = static_cast<const float *>(ops[0]->src[1]->data);
    const int width = weight->ne[0];
    const int rows = residual ? 4 : 1;
    int columns = 0;
    std::array<const void *, 2> extra = {};
    for (int i = 0; i < count; ++i) {
        columns += ops[i]->ne[0];
        if (i > 0) {
            extra[i - 1] = ops[i]->src[0]->data;
        }
    }

    auto & context = *static_cast<rknpu_buffer *>(weight->buffer->context);
    std::lock_guard<std::mutex> lock(context.mutex);
    if (!residual && width == 2048 && (count == 2 || rknpu_attention_weight(weight)) &&
            rknpu_submit_parallel_supported() &&
            rknpu_mul_mat_prefill_large(context, ops, count, width, columns, extra)) return true;
    float activation_scale;
    float residual_scale = 0.0f;
    if (!rknpu_quantize_activation(context, input, width, rows, activation_scale, residual_scale)) {
        return false;
    }

    if (residual && count == 1 && width == 6144 && columns == 2048) {
        const std::array decode_scales{activation_scale, residual_scale};
        if (rknpu_submit_parallel_supported() &&
                rknpu_mul_mat_prefill_large(context, ops, count, width, columns, extra, &decode_scales)) return true;
        if (rknpu_mul_mat_residual_decode(context, static_cast<const block_q8_0 *>(weight->data),
                    width, columns, static_cast<float *>(ops[0]->data), activation_scale, residual_scale)) return true;
    }

    auto found = context.w8a8_weights.find(weight->data);
    if (found != context.w8a8_weights.end() && found->second.extra != extra) {
        rknpu_i8_weights_free(context.npu, found->second.weight.packed);
        context.w8a8_weights.erase(found);
        found = context.w8a8_weights.end();
    }
    if (found == context.w8a8_weights.end()) {
        if (!context.npu) {
            context.npu = rknpu_create_context();
            if (!context.npu) {
                return false;
            }
        }
        std::vector<int8_t> codes(static_cast<size_t>(columns) * width);
        std::vector<float> scales(columns);
        std::vector<float> row(width);
        int column = 0;
        for (int i = 0; i < count; ++i) {
            const auto * blocks = static_cast<const block_q8_0 *>(ops[i]->src[0]->data);
            if (!rknpu_quantize_weights(blocks, width, ops[i]->ne[0], row.data(),
                    codes.data() + static_cast<size_t>(column) * width, scales.data() + column)) {
                return false;
            }
            column += ops[i]->ne[0];
        }
        auto * packed = rknpu_pack_i8(context, context.npu, rows, width, columns, codes.data());
        if (!packed) {
            return false;
        }
        found = context.w8a8_weights.emplace(
                weight->data, rknpu_grouped_weight{ extra, { packed, std::move(scales) } }).first;
    }

    context.sums.resize(rows * columns);
    const auto & sums = context.sums;
    const auto & packed = found->second.weight;
    const int status = rknpu_matmul_i8_prepacked(context.npu, rows, width, columns,
            context.activation.data(), context.sums.data(), packed.packed);
    if (status != 0) {
        GGML_LOG_ERROR("%s: RKNPU submit failed for %s (%d)\n", __func__, weight->name, status);
        return false;
    }
    if (residual) {
        auto * output = static_cast<float *>(ops[0]->data);
        for (int n = 0; n < columns; ++n) {
            output[n] = (sums[n] * activation_scale + sums[columns + n] * residual_scale) * packed.scales[n];
        }
    } else {
        int column = 0;
        for (int i = 0; i < count; ++i) {
            auto * output = static_cast<float *>(ops[i]->data);
            for (int n = 0; n < ops[i]->ne[0]; ++n, ++column) {
                output[n] = sums[column] * (activation_scale * packed.scales[column]);
            }
        }
    }
    return true;
}

bool rknpu_mul_mat_output(ggml_tensor * op) {
    const auto * weight = op->src[0];
    const auto * input = static_cast<const float *>(op->src[1]->data);
    const auto * blocks = static_cast<const block_q8_0 *>(weight->data);
    auto * output = static_cast<float *>(op->data);
    const int width = weight->ne[0];
    const int columns = weight->ne[1];
    const int n_tokens = op->src[1]->ne[1];
    const int groups = width / QK8_0;
    constexpr int rows = 4;
    auto & context = *static_cast<rknpu_buffer *>(weight->buffer->context);
    std::lock_guard<std::mutex> lock(context.mutex);

    if (!context.npu) {
        context.npu = rknpu_create_context();
        if (!context.npu) {
            return false;
        }
    }

    for (int start = 0; start < n_tokens; start += rows) {
        const int count = std::min(rows, n_tokens - start);
        std::array<float, rows> scales;
        float residual_scale = 0.0f;
        if (count == 1) {
            if (!rknpu_quantize_activation(context, input + start * width, width, rows, scales[0], residual_scale)) {
                return false;
            }
        } else {
            context.activation.resize(rows * width);
            for (int row = 0; row < count; ++row) {
                if (!rknpu_quantize_row(input + (start + row) * width,
                        context.activation.data() + row * width, width, scales[row])) {
                    return false;
                }
            }
            std::fill(context.activation.begin() + count * width, context.activation.end(), 0);
        }

        for (int col = 0; col < columns; col += rknpu_output_chunk) {
            const int cols = std::min(rknpu_output_chunk, columns - col);
            const auto * begin = blocks + static_cast<size_t>(col) * groups;
            if (count == 1 && rknpu_mul_mat_residual_decode(context, begin, width, cols,
                        output + start * columns + col, scales[0], residual_scale)) continue;
            auto found = context.output_weights.find(begin);
            if (found == context.output_weights.end()) {
                std::vector<int8_t> codes(static_cast<size_t>(cols) * width);
                std::vector<float> weight_scales(cols), row(width);
                if (!rknpu_quantize_weights(begin, width, cols, row.data(), codes.data(), weight_scales.data())) {
                    return false;
                }
                auto * packed = rknpu_pack_i8(context, context.npu, rows, width, cols, codes.data());
                if (!packed) {
                    return false;
                }
                found = context.output_weights.emplace(begin, rknpu_weight{ packed, std::move(weight_scales) }).first;
            }

            const auto & chunk = found->second;
            context.sums.resize(rows * cols);
            const int status = rknpu_matmul_i8_prepacked(context.npu, rows, width, cols,
                    context.activation.data(), context.sums.data(), chunk.packed);
            if (status != 0) {
                GGML_LOG_ERROR("%s: RKNPU submit failed for %s at column %d (%d)\n", __func__, weight->name, col, status);
                return false;
            }
            if (count == 1) {
                for (int n = 0; n < cols; ++n) {
                    output[start * columns + col + n] = (context.sums[n] * scales[0] +
                            context.sums[cols + n] * residual_scale) * chunk.scales[n];
                }
            } else {
                for (int row = 0; row < count; ++row) {
                    for (int n = 0; n < cols; ++n) {
                        output[(start + row) * columns + col + n] = context.sums[row * cols + n] *
                                (scales[row] * chunk.scales[n]);
                    }
                }
            }
        }
    }
    return true;
}

static bool rknpu_prefill_accumulate(int fd, rknpu_buffer_object & commands, const rknpu_buffer_object & output, int elements) {
    constexpr unsigned height = 32;
    const uint32_t base = output.dma_address;
    const uint32_t bytes = elements * sizeof(int32_t);
    rknpu_i32_program first, second;
    if (!rknpu_i32_encode(first, base + 3 * bytes, base, base + bytes, elements, rknpu_i32_op::add, {1, 0}, height) ||
            !rknpu_i32_encode(second, base, base + 3 * bytes, base + 2 * bytes, elements, rknpu_i32_op::add, {1, 0}, height) ||
            rknpu_buffer_begin_cpu(fd, &commands, 1, 0)) return false;
    std::array<rknpu_task, 2> tasks;
    const bool valid = rknpu_chain_pack(1, &commands, &tasks[0], 0, false, first.data(), first.size(), 0) == 0 &&
            rknpu_chain_pack(1, &commands, &tasks[1], 1, true, second.data(), second.size(), 0) == 0 &&
            rknpu_chain_verify(&commands, tasks.data(), tasks.size()) == 0;
    return rknpu_buffer_end_cpu(fd, &commands) == 0 && valid &&
            rknpu_submit_tasks(fd, tasks.data(), tasks.size(), &commands.handle, 1, &output.handle, 1,
                    RKNPU_SUBMIT_CHAINED) == 0;
}

static bool rknpu_prefill_accumulate_parallel(int fd, rknpu_buffer_object & commands, const rknpu_buffer_object & output, int elements) {
    constexpr int cores = 3;
    constexpr unsigned height = 32;
    constexpr size_t stride = 64;
    const int tile = GGML_PAD((elements + cores - 1) / cores, 4 * height);
    const uint32_t bytes = elements * sizeof(int32_t);
    std::array<rknpu_task, cores> first, second;
    if (rknpu_buffer_begin_cpu(fd, &commands, 1, 0)) return false;
    auto * program = static_cast<uint64_t *>(commands.ptr);
    for (int core = 0; core < cores; ++core) {
        const int count = std::min(tile, elements - core * tile);
        const uint32_t base = output.dma_address + core * tile * sizeof(int32_t);
        rknpu_i32_program add, sum;
        if (!rknpu_i32_encode(add, base + 3 * bytes, base, base + bytes, count, rknpu_i32_op::add, {1, 0}, height) ||
                !rknpu_i32_encode(sum, base, base + 3 * bytes, base + 2 * bytes, count, rknpu_i32_op::add, {1, 0}, height)) {
            rknpu_buffer_end_cpu(fd, &commands);
            return false;
        }
        static_assert(add.size() <= stride);
        const size_t a = core * stride, b = (cores + core) * stride;
        std::copy(add.begin(), add.end(), program + a);
        std::copy(sum.begin(), sum.end(), program + b);
        first[core] = {uint32_t(commands.dma_address + a * sizeof(uint64_t)), add.size()};
        second[core] = {uint32_t(commands.dma_address + b * sizeof(uint64_t)), sum.size()};
    }
    return rknpu_buffer_end_cpu(fd, &commands) == 0 &&
            rknpu_submit_parallel(fd, first.data(), first.size()) == 0 && rknpu_submit_parallel(fd, second.data(), second.size()) == 0;
}

__attribute__((target("+dotprod")))
static void rknpu_decode_cpu_tile(const int8_t * weights, const int8_t * input, int width, int count, int32_t * output) {
    for (int n = 0; n < count; n += 4) {
        const auto * tile = weights + size_t(n) * width;
        auto a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
        for (int k = 0; k < width; k += 16) {
            const auto row = vld1q_s8(input + k);
            const auto * codes = tile + 4 * k;
            a0 = vdotq_laneq_s32(a0, vld1q_s8(codes), row, 0);
            a1 = vdotq_laneq_s32(a1, vld1q_s8(codes + 16), row, 1);
            a2 = vdotq_laneq_s32(a2, vld1q_s8(codes + 32), row, 2);
            a3 = vdotq_laneq_s32(a3, vld1q_s8(codes + 48), row, 3);
        }
        vst1q_s32(output + n, vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3)));
    }
}

static bool rknpu_mul_mat_prefill_large(rknpu_buffer & context, ggml_tensor * const * ops, int op_count,
        int width, int columns, const std::array<const void *, 2> & extra, const std::array<float, 2> * decode_scales) {
    constexpr int cores = 3;
    constexpr int rows_per_job = 128;
    constexpr int tile_width = 2048;
    constexpr size_t command_words = 256;
    constexpr size_t bank = RKNPU_DMA_PADDING;
    // Split the contraction across cores when the full FFN Down input cannot fit in CBUF.
    const bool split_k = width == cores * tile_width;
    const int stride = split_k ? columns : GGML_PAD((columns + cores - 1) / cores, 32);
    const int tokens = ops[0]->src[1]->ne[1];
    const auto * weight = ops[0]->src[0];
    const bool decode = tokens == 1;
    if ((decode && split_k && !decode_scales) ||
            (!decode && tokens <= 32 && context.prefill_large_weights.find(weight->data) == context.prefill_large_weights.end()) ||
            (width != tile_width && (!split_k || columns != 2048)) ||
            (!split_k && columns <= 2 * stride) || (split_k && !rknpu_chain_enabled())) {
        return false;
    }
    if (context.qkv_fd < 0) context.qkv_fd = rknpu_device_open();
    const int fd = context.qkv_fd;
    if (fd < 0) return false;
    auto & input = context.prefill_input;
    auto & output = context.prefill_output;
    auto & commands = context.prefill_commands;
    const int output_width = split_k ? (cores + 1) * columns : columns;
    if (rknpu_buffer_ensure(fd, &input, size_t(rows_per_job) * width + bank) < 0 ||
            rknpu_buffer_ensure(fd, &output, size_t(rows_per_job) * output_width * sizeof(int32_t) + bank) < 0 ||
            rknpu_buffer_ensure(fd, &commands, cores * command_words * sizeof(uint64_t)) < 0) return false;

    auto found = context.prefill_large_weights.find(weight->data);
    if (found != context.prefill_large_weights.end() && found->second->extra != extra) {
        context.prefill_large_weights.erase(found);
        found = context.prefill_large_weights.end();
    }
    if (found == context.prefill_large_weights.end()) {
        context.erase_prefill_weight(weight->data);
        auto packed = std::make_unique<rknpu_qkv_weight>();
        packed->fd = fd;
        packed->extra = extra;
        packed->scales.resize(columns);
        std::vector<int8_t> codes(size_t(columns) * width);
        std::vector<float> row(width);
        int offset = 0;
        for (int i = 0; i < op_count; ++i) {
            const auto * blocks = static_cast<const block_q8_0 *>(ops[i]->src[0]->data);
            const int count = ops[i]->ne[0];
            if (!rknpu_quantize_weights(blocks, width, count, row.data(), codes.data() + size_t(offset) * width,
                        packed->scales.data() + offset)) return false;
            offset += count;
        }
        for (int core = 0; core < cores; ++core) {
            const int first = split_k ? 0 : core * stride;
            const int count = std::min(stride, columns - first);
            const int k_offset = split_k ? core * tile_width : 0;
            auto & storage = packed->weights[core];
            const size_t bytes = size_t(count) * tile_width;
            int allocated = rknpu_buffer_alloc(fd, bytes + bank, &storage);
            while (allocated && decode && context.reclaim_prefill_weights()) {
                allocated = rknpu_buffer_alloc(fd, bytes + bank, &storage);
            }
            if (allocated || rknpu_buffer_begin_cpu(fd, &storage, 1, 0)) return false;
            auto * dest = static_cast<int8_t *>(storage.ptr);
            for (int n = 0; n < count; ++n) {
                const auto * source = codes.data() + size_t(first + n) * width + k_offset;
                for (int k = 0; k < tile_width; k += 32) {
                    std::memcpy(dest + rknpu_weight_offset_i8(tile_width, n + 1, k + 1), source + k, 32);
                }
            }
            if (rknpu_buffer_end_cpu(fd, &storage)) return false;
        }
        found = context.prefill_large_weights.emplace(weight->data, std::move(packed)).first;
    }

    auto & packed = *found->second;
    const auto * source = static_cast<const float *>(ops[0]->src[1]->data);
    if (decode && split_k) {
        constexpr int rows = 2;
        auto & program = packed.commands;
        if (!program.handle && rknpu_buffer_alloc(fd, cores * command_words * sizeof(uint64_t), &program)) return false;
        if (packed.input_iova != input.dma_address || packed.output_iova != output.dma_address) {
            if (rknpu_buffer_begin_cpu(fd, &program, 1, 0)) return false;
            for (int core = 0; core < cores; ++core) {
                rknpu_matmul_program params{};
                const size_t offset = core * command_words;
                params.m = rows;
                params.k = tile_width;
                params.n = columns;
                params.input = {input.dma_address + size_t(core * tile_width * rows), RKNPU_TYPE_I8, RKNPU_LAYOUT_CUBE, 0};
                params.weights = {packed.weights[core].dma_address, RKNPU_TYPE_I8, RKNPU_LAYOUT_PACKED_WEIGHTS, 0};
                params.output = {output.dma_address + size_t(core * columns * rows) * sizeof(int32_t),
                        RKNPU_TYPE_I32, RKNPU_LAYOUT_CUBE, 0};
                params.commands = {static_cast<uint64_t *>(program.ptr) + offset, command_words, 0};
                if (rknpu_encode_matmul(&params)) return false;
                packed.tasks[core] = {uint32_t(program.dma_address + offset * sizeof(uint64_t)), params.commands.word_count};
            }
            if (rknpu_buffer_end_cpu(fd, &program)) return false;
            packed.input_iova = input.dma_address;
            packed.output_iova = output.dma_address;
        }
        auto * activation = static_cast<int8_t *>(input.ptr);
        for (int k = 0; k < width; k += 16) {
            std::memcpy(activation + 2 * k, context.activation.data() + k, 16);
            std::memcpy(activation + 2 * k + 16, context.activation.data() + width + k, 16);
        }
        const rknpu_buffer_range upload{0, size_t(width * rows)},
                                 download{0, size_t(columns * cores * rows) * sizeof(int32_t)};
        if (rknpu_buffer_end_cpu_ranges(fd, &input, &upload, 1) ||
                rknpu_submit_parallel(fd, packed.tasks.data(), packed.tasks.size()) ||
                rknpu_buffer_begin_cpu_ranges(fd, &output, &download, 1, 2000000000LL)) return false;
        const auto * sums = static_cast<const int32_t *>(output.ptr);
        auto * dest = static_cast<float *>(ops[0]->data);
        for (int n = 0; n < columns; n += 4) {
            const auto all = [&](int offset) {
                const auto * part = sums + 2 * n + offset;
                return vaddq_s32(vld1q_s32(part), vaddq_s32(vld1q_s32(part + rows * columns), vld1q_s32(part + 2 * rows * columns)));
            };
            const auto a = vmulq_n_f32(vcvtq_f32_s32(all(0)), (*decode_scales)[0]);
            const auto b = vmulq_n_f32(vcvtq_f32_s32(all(4)), (*decode_scales)[1]);
            vst1q_f32(dest + n, vmulq_f32(vaddq_f32(a, b), vld1q_f32(packed.scales.data() + n)));
        }
        return true;
    }
    if (decode) {
        const int cpu_columns = width == 2048 && columns == 12288 ? 768 : 0;
        if (cpu_columns && packed.cpu_weights.empty()) {
            packed.cpu_weights.resize(size_t(cores) * cpu_columns * width);
            for (int core = 0; core < cores; ++core) {
                const auto * source = static_cast<const int8_t *>(packed.weights[core].ptr);
                auto * dest = packed.cpu_weights.data() + size_t(core) * cpu_columns * width;
                for (int n = 0; n < cpu_columns; n += 4) {
                    for (int k = 0; k < width; k += 32) {
                        for (int c = 0; c < 4; ++c) {
                            const int column = stride - cpu_columns + n + c;
                            const auto * row = source + rknpu_weight_offset_i8(width, column + 1, k + 1);
                            for (int lane = 0; lane < 32; lane += 4) {
                                std::memcpy(dest + size_t(n) * width + 4 * (k + lane) + 4 * c, row + lane, 4);
                            }
                        }
                    }
                }
            }
        }
        auto & program = packed.commands;
        if (!program.handle && rknpu_buffer_alloc(fd, cores * command_words * sizeof(uint64_t), &program)) return false;
        if (packed.input_iova != input.dma_address || packed.output_iova != output.dma_address) {
            if (rknpu_buffer_begin_cpu(fd, &program, 1, 0)) return false;
            for (int core = 0; core < cores; ++core) {
                rknpu_matmul_program params{};
                const size_t offset = core * command_words;
                params.m = 1;
                params.k = width;
                params.n = std::min(stride, columns - core * stride) - cpu_columns;
                params.input = { input.dma_address, RKNPU_TYPE_I8, RKNPU_LAYOUT_CUBE, 0 };
                params.weights = { packed.weights[core].dma_address, RKNPU_TYPE_I8, RKNPU_LAYOUT_PACKED_WEIGHTS, 0 };
                params.output = { output.dma_address + size_t(core) * stride * sizeof(int32_t), RKNPU_TYPE_I32, RKNPU_LAYOUT_CUBE, 0 };
                params.commands = { static_cast<uint64_t *>(program.ptr) + offset, command_words, 0 };
                if (rknpu_encode_matmul(&params)) return false;
                packed.tasks[core] = {uint32_t(program.dma_address + offset * sizeof(uint64_t)), params.commands.word_count};
            }
            if (rknpu_buffer_end_cpu(fd, &program)) return false;
            packed.input_iova = input.dma_address;
            packed.output_iova = output.dma_address;
        }
        float scale;
        const rknpu_buffer_range upload{0, size_t(width)}, download{0, size_t(columns) * sizeof(int32_t)};
        if (!rknpu_quantize_row(source, static_cast<int8_t *>(input.ptr), width, scale) ||
                rknpu_buffer_end_cpu_ranges(fd, &input, &upload, 1)) return false;
        const auto * sums = static_cast<const int32_t *>(output.ptr);
        std::array<int32_t, 12288> combined;
        if (cpu_columns) {
            context.sums.resize(columns);
            for (int core = 0; core < cores; ++core) {
                auto & worker = context.prefill_workers[core];
                if (!worker) worker = std::make_shared<rknpu_cpu_worker>([core] { rknpu_pin_worker(core + 1, 0); });
            }
            try {
                for (int core = 0; core < cores; ++core) {
                    context.prefill_workers[core]->submit([&, core] {
                        rknpu_decode_cpu_tile(packed.cpu_weights.data() + size_t(core) * cpu_columns * width,
                                static_cast<const int8_t *>(input.ptr), width, cpu_columns,
                                context.sums.data() + (core + 1) * stride - cpu_columns);
                    });
                }
            } catch (...) {
                for (auto & worker : context.prefill_workers) worker->wait();
                throw;
            }
        }
        const bool submitted = rknpu_submit_parallel(fd, packed.tasks.data(), packed.tasks.size()) == 0;
        if (cpu_columns) {
            for (auto & worker : context.prefill_workers) worker->wait();
        }
        if (!submitted || rknpu_buffer_begin_cpu_ranges(fd, &output, &download, 1, 2000000000LL)) return false;
        if (cpu_columns) {
            for (int core = 0; core < cores; ++core) {
                std::copy_n(sums + core * stride, stride - cpu_columns, combined.data() + core * stride);
                std::copy_n(context.sums.data() + (core + 1) * stride - cpu_columns, cpu_columns,
                        combined.data() + (core + 1) * stride - cpu_columns);
            }
            sums = combined.data();
        }
        for (int i = 0, column = 0; i < op_count; ++i) {
            auto * result = static_cast<float *>(ops[i]->data);
            for (int n = 0; n < ops[i]->ne[0]; n += 4, column += 4) {
                const auto gain = vmulq_n_f32(vld1q_f32(packed.scales.data() + column), scale);
                vst1q_f32(result + n, vmulq_f32(vcvtq_f32_s32(vld1q_s32(sums + column)), gain));
            }
        }
        return true;
    }
    std::array<float, rows_per_job> scales;
    std::array<rknpu_task, cores> tasks;
    constexpr int row_group = 4;
    for (int start = 0; start < tokens; start += rows_per_job) {
        const int count = std::min(tokens - start, rows_per_job);
        const int rows = GGML_PAD(count, 4);
        auto * activations = static_cast<int8_t *>(input.ptr);
        auto * program = static_cast<uint64_t *>(commands.ptr);
        if (rknpu_buffer_begin_cpu(fd, &commands, 1, 0)) return false;
        const int workers = count >= 64 ? (columns >= 2048 ? 3 : 1) : 0;
        std::array<int, 4> limits{};
        for (int w = 0; w < workers; ++w) {
            auto & worker = context.prefill_workers[w];
            if (!worker) {
                worker = std::make_shared<rknpu_cpu_worker>([w] { rknpu_pin_worker(3 - w, 0); });
            }
            limits[w + 1] = GGML_PAD(count * (w + 1) / (workers + 1), 16);
        }
        const auto pack = [&](int begin, int end) {
            std::array<int8_t, row_group * cores * tile_width> codes;
            for (int m = begin; m < end; m += row_group) {
                const int valid = std::min(row_group, count - m);
                for (int i = 0; i < valid; ++i) {
                    if (!rknpu_quantize_row(source + size_t(start + m + i) * width, codes.data() + i * width,
                                width, scales[m + i])) return false;
                }
                std::fill_n(codes.data() + valid * width, (row_group - valid) * width, 0);
                for (int k = 0; k < width; k += 16) {
                    auto * dest = activations + size_t(k) * rows + m * 16;
                    for (int i = 0; i < row_group; ++i) {
                        std::memcpy(dest + i * 16, codes.data() + i * width + k, 16);
                    }
                }
            }
            return true;
        };
        std::array<bool, 3> status{};
        for (int w = 0; w < workers; ++w) {
            context.prefill_workers[w]->submit([&, w] { status[w] = pack(limits[w], limits[w + 1]); });
        }
        bool packed_ok = pack(limits[workers], rows);
        for (int w = 0; w < workers; ++w) {
            context.prefill_workers[w]->wait();
            packed_ok &= status[w];
        }
        if (!packed_ok) return false;
        for (int core = 0; core < cores; ++core) {
            rknpu_matmul_program params{};
            params.m = rows;
            params.k = tile_width;
            params.n = split_k ? columns : std::min(stride, columns - core * stride);
            params.input = { input.dma_address + (split_k ? size_t(core) * rows * tile_width : 0), RKNPU_TYPE_I8, RKNPU_LAYOUT_CUBE, 0 };
            params.weights = { packed.weights[core].dma_address, RKNPU_TYPE_I8, RKNPU_LAYOUT_PACKED_WEIGHTS, 0 };
            params.output = { output.dma_address + size_t(core) * stride * rows * sizeof(int32_t), RKNPU_TYPE_I32, RKNPU_LAYOUT_CUBE, 0 };
            params.commands = { program + core * command_words, command_words, 0 };
            if (rknpu_encode_matmul(&params)) return false;
            tasks[core] = { uint32_t(commands.dma_address + core * command_words * sizeof(uint64_t)), params.commands.word_count };
        }
        const rknpu_buffer_range upload{0, size_t(rows) * width}, download{0, size_t(rows) * columns * sizeof(int32_t)};
        if (rknpu_buffer_end_cpu_ranges(fd, &input, &upload, 1) || rknpu_buffer_end_cpu(fd, &commands) ||
                rknpu_submit_parallel(fd, tasks.data(), tasks.size()) ||
                (split_k && !(rows >= 64 ?
                        rknpu_prefill_accumulate_parallel(fd, commands, output, rows * columns) :
                        rknpu_prefill_accumulate(fd, commands, output, rows * columns))) ||
                rknpu_buffer_begin_cpu_ranges(fd, &output, &download, 1, 2000000000LL)) return false;
        const auto * sums = static_cast<const int32_t *>(output.ptr);
        // Reuse cache lines from the device's four-channel output surfaces.
        constexpr int row_block = 32, column_block = 64;
        const auto unpack = [&](int begin, int end) {
            int offset = 0;
            for (int i = 0; i < op_count; ++i) {
                const int outputs = ops[i]->ne[0];
                auto * dest = static_cast<float *>(ops[i]->data) + size_t(start) * outputs;
                for (int first_m = begin; first_m < end; first_m += row_block) {
                    for (int first_n = 0; first_n < outputs; first_n += column_block) {
                        const int end_m = std::min(end, first_m + row_block);
                        const int end_n = std::min(outputs, first_n + column_block);
                        for (int m = first_m; m < end_m; ++m) {
                            const auto scale = vdupq_n_f32(scales[m]);
                            for (int n = first_n; n < end_n; n += 4) {
                                const int column = offset + n;
                                const auto * acc = sums + size_t(column) * rows + m * 4;
                                const auto dot = vld1q_s32(acc);
                                const auto gain = vmulq_f32(scale, vld1q_f32(packed.scales.data() + column));
                                vst1q_f32(dest + m * outputs + n, vmulq_f32(vcvtq_f32_s32(dot), gain));
                            }
                        }
                    }
                }
                offset += outputs;
            }
        };
        for (int w = 0; w < workers; ++w) {
            context.prefill_workers[w]->submit([&, w] { unpack(limits[w], limits[w + 1]); });
        }
        unpack(limits[workers], count);
        for (int w = 0; w < workers; ++w) {
            context.prefill_workers[w]->wait();
        }
    }
    return true;
}

bool rknpu_mul_mat_prefill(ggml_tensor * const * ops, int op_count) {
    auto * op = ops[0];
    const auto * weight = op->src[0];
    const auto * input = static_cast<const float *>(op->src[1]->data);
    const int width = weight->ne[0];
    int columns = weight->ne[1];
    std::array<const void *, 2> extra{};
    for (int i = 1; i < op_count; ++i) {
        columns += ops[i]->ne[0];
        extra[i - 1] = ops[i]->src[0]->data;
    }
    const int rows = op->src[1]->ne[1];
    constexpr int rows_per_job = 32;
    auto & context = *static_cast<rknpu_buffer *>(weight->buffer->context);
    std::lock_guard<std::mutex> lock(context.mutex);

    if (rknpu_submit_parallel_supported() &&
            rknpu_mul_mat_prefill_large(context, ops, op_count, width, columns, extra)) {
        return true;
    }
    context.prefill_large_weights.erase(weight->data);
    if (!context.prefill) {
        context.prefill = rknpu_i8_ctx_create_prefill(3, rows_per_job);
        if (!context.prefill) {
            return false;
        }
    }
    auto found = context.prefill_weights.find(weight->data);
    if (found != context.prefill_weights.end() && found->second.extra != extra) {
        context.erase_prefill_weight(weight->data);
        found = context.prefill_weights.end();
    }
    if (found == context.prefill_weights.end()) {
        std::vector<int8_t> codes(static_cast<size_t>(columns) * width);
        std::vector<float> scales(columns), row(width);
        int column = 0;
        for (int i = 0; i < op_count; ++i) {
            const auto * blocks = static_cast<const block_q8_0 *>(ops[i]->src[0]->data);
            const int outputs = ops[i]->ne[0];
            if (!rknpu_quantize_weights(blocks, width, outputs, row.data(),
                    codes.data() + size_t(column) * width, scales.data() + column)) return false;
            column += outputs;
        }
        auto * packed = rknpu_pack_i8(context, context.prefill, rows_per_job, width, columns, codes.data());
        if (!packed) {
            return false;
        }
        found = context.prefill_weights.emplace(weight->data, rknpu_grouped_weight{extra, {packed, std::move(scales)}}).first;
    }

    const auto & cache = found->second.weight;
    std::array<float, rows_per_job> input_scales;
    context.activation.resize(static_cast<size_t>(rows_per_job) * width);
    context.sums.resize(static_cast<size_t>(rows_per_job) * columns);
    for (int start = 0; start < rows; start += rows_per_job) {
        const int count = std::min(rows_per_job, rows - start);
        const int padded = (count + 3) / 4 * 4;
        for (int row = 0; row < count; ++row) {
            if (!rknpu_quantize_row(input + (start + row) * width,
                    context.activation.data() + row * width, width, input_scales[row])) {
                return false;
            }
        }
        std::fill(context.activation.begin() + count * width, context.activation.begin() + padded * width, 0);
        const int status = rknpu_matmul_i8_prepacked(context.prefill, padded, width, columns,
                context.activation.data(), context.sums.data(), cache.packed);
        if (status != 0) {
            GGML_LOG_ERROR("%s: RKNPU submit failed for %s (%d)\n", __func__, weight->name, status);
            return false;
        }
        int offset = 0;
        for (int i = 0; i < op_count; ++i) {
            const int outputs = ops[i]->ne[0];
            auto * output = static_cast<float *>(ops[i]->data);
            for (int row = 0; row < count; ++row) {
                for (int n = 0; n < outputs; ++n) {
                    output[(start + row) * outputs + n] = context.sums[row * columns + offset + n] *
                            (input_scales[row] * cache.scales[offset + n]);
                }
            }
            offset += outputs;
        }
    }
    return true;
}
