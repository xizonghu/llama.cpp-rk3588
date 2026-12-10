#pragma once

#include "ggml-cpp.h"
#include "kernel/rknpu_api.h"

#include <array>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

inline int rknpu_plan_cube_matmul(uint32_t m, uint32_t k, uint32_t n, rknpu_data_type type,
        rknpu_data_type output, rknpu_matmul_tile & tile) {
    rknpu_matmul_program program{};
    program.m = m;
    program.k = k;
    program.n = n;
    program.input = { 0, type, RKNPU_LAYOUT_CUBE, 0 };
    program.weights = { 0, type, RKNPU_LAYOUT_PACKED_WEIGHTS, 0 };
    program.output = { 0, output, RKNPU_LAYOUT_CUBE, 0 };
    return rknpu_plan_matmul(&program, &tile);
}

struct rknpu_weight {
    rknpu_i8_weights * packed;
    std::vector<float> scales;
};

struct rknpu_grouped_weight {
    std::array<const void *, 2> extra;
    rknpu_weight weight;
};

struct rknpu_split_q8_0_weight {
    std::vector<int8_t> codes;
    std::vector<ggml_fp16_t> scales;

    void dequantize_row(int width, int column, float * row) const;
};

struct rknpu_qkv_weight {
    int fd;
    std::array<const void *, 2> extra;
    std::array<rknpu_buffer_object, 3> weights{};
    rknpu_buffer_object commands{};
    std::array<rknpu_task, 3> tasks;
    std::vector<float> scales;
    std::vector<int8_t> cpu_weights;
    uint32_t input_iova = 0, output_iova = 0;

    ~rknpu_qkv_weight();
};

struct rknpu_i4_weight {
    const void * second;
    rknpu_i4_weights * packed;
    std::vector<float> scales;
};

struct rknpu_fp16_weight_deleter {
    rknpu_f16_stream * stream;
    void operator()(rknpu_f16_weights * weight) const;
};

struct rknpu_fp16_weight {
    std::vector<_Float16> dense;
    std::vector<std::unique_ptr<rknpu_f16_weights, rknpu_fp16_weight_deleter>> resident;
};

class rknpu_cpu_worker;
struct rknpu_rknn_projection;

struct rknpu_buffer {
    ggml_backend_buffer_ptr host;
    bool mapped = false;
    rknpu_i8_ctx * npu = nullptr;
    rknpu_i4_ctx * npu4 = nullptr;
    rknpu_i8_ctx * prefill = nullptr;
    rknpu_f16_stream * fp16_stream = nullptr;
    bool tried_npu4 = false;
    std::unordered_map<const void *, rknpu_i4_weight> w4_weights;
    std::mutex mutex;
    std::unordered_map<const void *, rknpu_grouped_weight> weights;
    std::unordered_map<const void *, rknpu_grouped_weight> w8a8_weights;
    std::unordered_map<const void *, rknpu_weight> output_weights;
    std::unordered_map<const void *, rknpu_grouped_weight> prefill_weights;
    std::unordered_map<const void *, rknpu_fp16_weight> fp16_weights;
    std::unordered_map<const void *, rknpu_split_q8_0_weight> attention_weights;
    std::unordered_map<const void *, std::shared_ptr<rknpu_rknn_projection>> rknn_projections;
    size_t fp16_resident_bytes = 0;
    bool fp16_output_resident = false;

    std::vector<int8_t> activation;
    std::vector<float> residual;
    std::vector<int32_t> sums;
    std::vector<float> groupwise_output;

    int qkv_fd = -1;
    rknpu_buffer_object qkv_input{}, qkv_output{};
    rknpu_buffer_object residual_input{}, residual_output{};
    std::unordered_map<const void *, std::unique_ptr<rknpu_qkv_weight>> residual_weights;
    std::unordered_map<const void *, std::unique_ptr<rknpu_qkv_weight>> qkv_weights;
    rknpu_buffer_object prefill_input{}, prefill_output{}, prefill_commands{};
    std::unordered_map<const void *, std::unique_ptr<rknpu_qkv_weight>> prefill_large_weights;
    std::array<std::shared_ptr<rknpu_cpu_worker>, 3> prefill_workers;

    bool erase_prefill_weight(const void * data);
    bool reclaim_prefill_weights();
    const rknpu_split_q8_0_weight * split_attention_weight(const ggml_tensor * weight);
    void invalidate_attention_weights(const ggml_tensor * tensor, size_t offset, size_t size);
    void clear_weights();
    ~rknpu_buffer();
};

rknpu_buffer * rknpu_kv_buffer(ggml_backend_buffer_t buffer);

struct rknpu_i32_math;

struct rknpu_rope_tables {
    std::vector<_Float16> cosine;
    std::vector<_Float16> sine;
    rknpu_buffer_object data{}, commands{};
};

struct rknpu_rope_pair {
    rknpu_buffer_object input{}, weights{}, output{}, commands{};
    int position = -1;
};

struct rknpu_flash_context {
    int fd = -1;
    rknpu_f16_matmul_batch * qk = nullptr;
    rknpu_f16_matmul_batch * av = nullptr;
    rknpu_f16_exp_batch * exp = nullptr;
    std::vector<_Float16> queries, keys, values, scores, exponent, av_results;
    std::vector<uint8_t> live;
    rknpu_rope_tables rope;
    rknpu_rope_pair rope_pair;
    std::unique_ptr<rknpu_i32_math> integer_math;

    rknpu_flash_context();
    ~rknpu_flash_context();
};

bool rknpu_supports_flash_attn(const ggml_tensor * op);
bool rknpu_flash_attn(rknpu_flash_context & ctx, ggml_tensor * op);
bool rknpu_supports_flash_attn_i8(const ggml_tensor * op);
bool rknpu_flash_attn_i8(rknpu_i32_math & math, ggml_tensor * op);
bool rknpu_supports_swiglu(const ggml_tensor * op);
bool rknpu_swiglu(int fd, ggml_tensor * op);
bool rknpu_supports_binary(const ggml_tensor * op);
bool rknpu_add(int fd, ggml_tensor * op);
bool rknpu_mul(int fd, ggml_tensor * op);
bool rknpu_supports_rope(const ggml_tensor * op);
bool rknpu_supports_host_rope(const ggml_tensor * op);
void rknpu_host_rope(ggml_tensor * op);
bool rknpu_rope(int fd, rknpu_rope_tables & tables, ggml_tensor * op);
int rknpu_find_rope_pair(ggml_cgraph * graph, int first, ggml_tensor * const * projections, ggml_tensor * (&rotations)[2]);
bool rknpu_prepare_rope_pair(int fd, rknpu_rope_pair & pair, ggml_tensor * const * rotations);
bool rknpu_compute_rope_pair(int fd, rknpu_rope_pair & pair, ggml_tensor * const * rotations);
bool rknpu_supports_rms_norm(const ggml_tensor * op);
bool rknpu_rms_norm(int fd, ggml_tensor * op);
bool rknpu_supports_get_rows(const ggml_tensor * op);
bool rknpu_get_rows(int fd, ggml_tensor * op);
bool rknpu_supports_argmax(const ggml_tensor * op);
bool rknpu_positive_step(int fd, _Float16 * data, int count);
bool rknpu_argmax(int fd, ggml_tensor * op);
bool rknpu_supports_mul_mat(ggml_backend_buffer_type_t buft, const ggml_tensor * op);
bool rknpu_fp16_matmul_enabled();
bool rknpu_mul_mat_fp16(int fd, ggml_tensor * op);
bool rknpu_w8a8_enabled();
bool rknpu_attention_weight(const ggml_tensor * weight);
bool rknpu_quantize_row(const float * input, int8_t * codes, int width, float & scale);
#ifdef GGML_RKNPU_RKNN
bool rknpu_supports_rknn_qkvo(const ggml_tensor * op);
bool rknpu_mul_mat_rknn(ggml_tensor * const * ops, int count);
#endif
bool rknpu_w8a8_down(const ggml_tensor * weight);
bool rknpu_w8a8_attention_output(const ggml_tensor * weight);
bool rknpu_w8a8_output(const ggml_tensor * weight);
int rknpu_w8a8_group(ggml_backend_dev_t device, ggml_cgraph * graph, int index, ggml_tensor * (&ops)[3]);
void rknpu_reorder_projections(ggml_backend_dev_t device, ggml_cgraph * graph);
bool rknpu_is_attention_group(ggml_tensor * const * ops, int count);
bool rknpu_mul_mat(ggml_tensor * op);
bool rknpu_mul_mat_attention(ggml_tensor * const * ops, int count, _Float16 * rope_input);
bool rknpu_mul_mat_qkv(ggml_tensor * const * ops, _Float16 * rope_input);
bool rknpu_mul_mat_w8a8(ggml_tensor * const * ops, int count, bool residual);
bool rknpu_mul_mat_output(ggml_tensor * op);
bool rknpu_mul_mat_prefill(ggml_tensor * const * ops, int count);
