#include "rknpu-impl.h"
#include "kernel/rknn-matmul.h"

#include "ggml-backend-impl.h"

#include <arm_neon.h>

#include <array>
#include <memory>

struct rknpu_rknn_projection {
    std::unique_ptr<rknpu_rknn_matmul, decltype(&rknpu_rknn_matmul_free)> matmul{nullptr, rknpu_rknn_matmul_free};
    std::array<const void *, 2> extra{};
    std::vector<float> scales;
};

bool rknpu_supports_rknn_qkvo(const ggml_tensor * op) {
    const auto * weight = op->src[0];
    return rknpu_attention_weight(weight) && weight->type == GGML_TYPE_Q8_0 &&
            weight->ne[0] > 0 && weight->ne[0] <= 10240 && weight->ne[0] % 32 == 0 &&
            weight->ne[1] > 0 && weight->ne[1] <= 16384 && weight->ne[1] % 32 == 0 &&
            op->src[1]->ne[1] > 0 && op->src[1]->ne[1] <= 512;
}

bool rknpu_mul_mat_rknn(ggml_tensor * const * ops, int count) {
    const auto * weight = ops[0]->src[0];
    const auto * input = ops[0]->src[1];
    const int width = weight->ne[0], rows = input->ne[1];
    auto & context = *static_cast<rknpu_buffer *>(weight->buffer->context);
    const std::lock_guard<std::mutex> lock(context.mutex);
    std::array<const void *, 2> extra{};
    int columns = 0;
    for (int i = 0; i < count; ++i) {
        const auto * tensor = ops[i]->src[0];
        if (!rknpu_supports_rknn_qkvo(ops[i]) || tensor->buffer != weight->buffer ||
                ops[i]->src[1] != input || tensor->ne[0] != width || !ops[i]->data) return false;
        columns += tensor->ne[1];
        if (i > 0) extra[i - 1] = tensor->data;
    }

    auto found = context.rknn_projections.find(weight->data);
    if (found == context.rknn_projections.end() || found->second->extra != extra ||
            found->second->scales.size() != size_t(columns)) {
        auto projection = std::make_shared<rknpu_rknn_projection>();
        projection->matmul.reset(rknpu_rknn_matmul_create(width, columns));
        if (!projection->matmul) return false;
        projection->extra = extra;
        projection->scales.resize(columns);
        std::vector<float> row(width);
        std::vector<int8_t> codes(width);
        int offset = 0;
        for (int i = 0; i < count; ++i) {
            const auto * tensor = ops[i]->src[0];
            const auto * split = context.split_attention_weight(tensor);
            if (!split) return false;
            for (int column = 0; column < tensor->ne[1]; ++column, ++offset) {
                split->dequantize_row(width, column, row.data());
                if (!rknpu_quantize_row(row.data(), codes.data(), width, projection->scales[offset])) return false;
                rknpu_rknn_matmul_pack_row(projection->matmul.get(), offset, codes.data());
            }
        }
        found = context.rknn_projections.insert_or_assign(weight->data, std::move(projection)).first;
    }
    const auto & projection = *found->second;
    context.activation.resize(size_t(rows) * width);
    std::array<float, 512> input_scales;
    const auto * source = static_cast<const float *>(input->data);
    for (int row = 0; row < rows; ++row) {
        const size_t offset = size_t(row) * width;
        if (!rknpu_quantize_row(source + offset, context.activation.data() + offset, width, input_scales[row])) return false;
    }
    const auto * sums = rknpu_rknn_matmul_run(projection.matmul.get(), rows, context.activation.data());
    if (!sums) return false;

    int offset = 0;
    for (int i = 0; i < count; ++i) {
        const int outputs = ops[i]->ne[0];
        auto * result = static_cast<float *>(ops[i]->data);
        for (int row = 0; row < rows; ++row) {
            const auto * values = sums + size_t(row) * columns + offset;
            for (int column = 0; column < outputs; column += 4) {
                const auto scales = vmulq_n_f32(vld1q_f32(projection.scales.data() + offset + column), input_scales[row]);
                const auto result_vec = vmulq_f32(vcvtq_f32_s32(vld1q_s32(values + column)), scales);
                vst1q_f32(result + size_t(row) * outputs + column, result_vec);
            }
        }
        offset += outputs;
    }
    return true;
}
