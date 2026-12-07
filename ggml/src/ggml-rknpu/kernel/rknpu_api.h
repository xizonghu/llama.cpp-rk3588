#ifndef RKNPU_KERNEL_API_H
#define RKNPU_KERNEL_API_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RKNPU_DMA_PADDING 32768u
#define RKNPU_SUBMIT_CHAINED (1u << 0)
#define RKNPU_SUBMIT_POOL_DONE (1u << 1)
#define RKNPU_I32_PROGRAM_WORDS 44u
#define RKNPU_F16_MATMUL_SLOT_WORDS 256u

typedef struct {
    uint32_t handle;
    uint64_t dma_address;
    size_t size;
    void * ptr;
    uint64_t private_mapping_offset;
    uint64_t private_object;
} rknpu_buffer_object;

typedef struct {
    uint64_t offset, size;
} rknpu_buffer_range;

typedef struct {
    const rknpu_buffer_object * buffer;
    size_t offset_bytes;
} rknpu_buffer_view;

typedef struct {
    uint32_t regcmd, regcmd_count;
} rknpu_task;

// Encoders set word_count to zero on failure and leave data unchanged.
typedef struct {
    uint64_t * data;
    size_t capacity_words;
    uint32_t word_count;
} rknpu_command_buffer;

typedef enum {
    RKNPU_TYPE_I8,
    RKNPU_TYPE_I16,
    RKNPU_TYPE_I32,
    RKNPU_TYPE_F16,
    RKNPU_TYPE_F32,
} rknpu_data_type;

typedef enum {
    RKNPU_LAYOUT_CUBE,
    RKNPU_LAYOUT_PACKED_WEIGHTS,
    RKNPU_LAYOUT_ROW_MAJOR,
} rknpu_layout;

typedef struct {
    rknpu_buffer_view storage;
    uint32_t rows, columns;
    rknpu_data_type type;
    rknpu_layout layout;
    uint32_t row_stride_bytes;
} rknpu_tensor_view;

typedef struct {
    rknpu_tensor_view input, weights, output;
} rknpu_f16_matmul;

typedef struct {
    uint64_t iova;
    rknpu_data_type type;
    rknpu_layout layout;
    // Row-major only. A and C support 16-byte-aligned pitch on FP16 input.
    uint32_t row_stride_bytes;
} rknpu_matmul_operand;

typedef struct {
    rknpu_buffer_view bias;
    float scale;
    int8_t zero_point;
} rknpu_matmul_requant;

typedef struct {
    uint32_t m, k, n;
    rknpu_matmul_operand input, weights, output;
    rknpu_command_buffer commands;
    bool accumulate, ew_mul;
    uint64_t add_iova;
    int32_t output_offset;
    rknpu_matmul_requant requant;
} rknpu_matmul_program;

typedef struct {
    int m, k, n;
    size_t input_bytes, weights_bytes, output_bytes, bias_bytes;
    uint32_t input_channel_block, weight_column_block, weight_channel_block, output_channel_block;
} rknpu_matmul_tile;

typedef enum {
    RKNPU_I32_MAXIMUM,
    RKNPU_I32_MINIMUM,
    RKNPU_I32_ADD,
    RKNPU_I32_SUBTRACT,
    RKNPU_I32_MULTIPLY,
    RKNPU_I32_MULTIPLY_SHIFT,
} rknpu_i32_opcode;

typedef enum {
    RKNPU_OUTPUT_I32,
    RKNPU_OUTPUT_I16,
} rknpu_output_type;

typedef struct {
    unsigned multiplier, shift;
} rknpu_i32_scale;

typedef enum {
    RKNPU_ACT_SIGMOID,
    RKNPU_ACT_RSQRT,
    RKNPU_ACT_RECIPROCAL,
    RKNPU_ACT_EXP,
} rknpu_activation;

typedef enum {
    RKNPU_POOL_AVG,
    RKNPU_POOL_MAX,
    RKNPU_POOL_MIN,
} rknpu_pool_kind;

typedef enum {
    RKNPU_F16_ADD,
    RKNPU_F16_MUL,
    RKNPU_F16_MIN,
    RKNPU_F16_MAX,
} rknpu_f16_binary_op;

typedef struct rknpu_f16_stream rknpu_f16_stream;
typedef struct rknpu_f16_weights rknpu_f16_weights;
typedef struct rknpu_f16_matmul_batch rknpu_f16_matmul_batch;
typedef struct rknpu_f16_exp_batch rknpu_f16_exp_batch;
typedef struct rknpu_i8_ctx rknpu_i8_ctx;
typedef struct rknpu_i8_weights rknpu_i8_weights;
typedef struct rknpu_i4_ctx rknpu_i4_ctx;
typedef struct rknpu_i4_weights rknpu_i4_weights;

int rknpu_device_open(void);
void rknpu_device_close(int fd);
void rknpu_pin_worker(int index, int base);

// Zero-initialize buffer objects before the first allocation. Use the same fd for their lifetime.
// The private fields belong to the kernel. Release buffers before closing the fd.
int rknpu_buffer_alloc(int fd, size_t size, rknpu_buffer_object * buffer);
// Returns 0 on reuse, 1 on allocation, or a negative error. Growth frees the old buffer first and discards its data and addresses.
int rknpu_buffer_ensure(int fd, rknpu_buffer_object * buffer, size_t size);
void rknpu_buffer_free(int fd, rknpu_buffer_object * buffer);
// Begin CPU access before touching the mapping. timeout_ns is relative. Zero polls without waiting.
// Pass write = 1 for writes. End CPU access before device use.
int rknpu_buffer_begin_cpu(int fd, rknpu_buffer_object * buffer, int write, uint64_t timeout_ns);
int rknpu_buffer_end_cpu(int fd, rknpu_buffer_object * buffer);
// Byte ranges must be in bounds, nonempty, sorted, and disjoint. Count zero selects the whole buffer.
int rknpu_buffer_begin_cpu_ranges(int fd, rknpu_buffer_object * buffer, const rknpu_buffer_range * ranges,
        unsigned count, uint64_t timeout_ns);
int rknpu_buffer_end_cpu_ranges(int fd, rknpu_buffer_object * buffer, const rknpu_buffer_range * ranges, unsigned count);

bool rknpu_chain_enabled(void);
size_t rknpu_chain_words(uint32_t words);
// Each call fills one task. Offsets and stride are in uint64_t words. Set last on the final fixed-size segment.
int rknpu_chain_pack(bool chained, rknpu_buffer_object * commands, rknpu_task * task,
        size_t index, bool last, const uint64_t * program, uint32_t words, size_t stride);
// Use next_offset == offset for the final task.
int rknpu_chain_pack_at(rknpu_buffer_object * commands, rknpu_task * task,
        size_t offset, size_t next_offset, const uint64_t * program, uint32_t words, uint32_t next_words);
int rknpu_chain_verify(const rknpu_buffer_object * commands, const rknpu_task * tasks, int count);
// A successful submit may still be in flight. Keep referenced buffers alive and wait on device-written buffers before CPU access or reuse.
// Include command and data handles in the access lists. timeout_ms is the submit timeout when the provider waits in submit.
int rknpu_submit_program(int fd, const rknpu_buffer_object * commands, uint32_t words,
        const uint32_t * inputs, uint32_t input_count, const uint32_t * outputs, uint32_t output_count, uint32_t timeout_ms);
// Use RKNPU_SUBMIT_POOL_DONE for the final task in a chain or for every task in an unchained list if they finish on the pooling unit.
int rknpu_submit_tasks(int fd, const rknpu_task * tasks, uint32_t count,
        const uint32_t * inputs, uint32_t input_count, const uint32_t * outputs, uint32_t output_count, uint32_t flags);
bool rknpu_submit_parallel_supported(void);
// Requires exactly three independent tasks, one per core.
int rknpu_submit_parallel(int fd, const rknpu_task * tasks, uint32_t count);

// Supported pairs are I8/I8 -> I32 or I8, I16/I16 -> I32 and F16/F16 -> F16 or F32.
// output_offset applies to I8 inputs with I32 output. add_iova refers to a cube.
// I8 output uses cube operands and full K per tile, with K and N multiples of 32.
// Requant scales the biased accumulator, rounds, adds zero_point and saturates to I8.
// Bias is a 16-byte-aligned DMA vector of N INT32 values. Use a zero-filled vector for no bias.
int rknpu_encode_matmul(rknpu_matmul_program * program);
// Uses dimensions, types, layouts and strides from program. Returns the task count or a negative error.
// Byte counts are per tile including layout padding. Add RKNPU_DMA_PADDING after each allocation.
// A single FP16 row is planned as four rows. Supply zero-filled padding when running the tile.
int rknpu_plan_matmul(const rknpu_matmul_program * program, rknpu_matmul_tile * tile);
// A view describes one F16 or F32 matrix. Cube is C2 = 16 / element size. Packed FP16 weights are [N/16][K/32][16][32].
// Row-major views specify a byte stride. The byte count includes layout padding and excludes DMA tail padding.
int rknpu_tensor_bytes(rknpu_tensor_view view, size_t * bytes);
int rknpu_plan_f16_matmul(const rknpu_f16_matmul * matmul, rknpu_matmul_tile * tile);
// Each item is one tile. The output is F16 or raw F32. Inputs and output must be on the submitting device.
int rknpu_encode_f16_matmul(rknpu_command_buffer * commands, const rknpu_f16_matmul * matmul);
// Reserve RKNPU_F16_MATMUL_SLOT_WORDS per item. Command slots must be disjoint from tensor views.
// Bracket command writes with CPU access and submit only if the whole batch packed successfully.
int rknpu_pack_f16_matmul_batch(bool chained, rknpu_buffer_object * commands,
        const rknpu_f16_matmul * matmuls, uint32_t count, rknpu_task * tasks, uint32_t task_capacity);
// Write a region of an FP16 DMA matrix from host binary16 rows. Transpose swaps source rows and columns.
// Use a zero-initialized matrix when only part of a padded tile is written.
int rknpu_upload_f16(int fd, rknpu_tensor_view dst, uint32_t row, uint32_t column,
        const void * src, size_t src_stride_bytes, uint32_t rows, uint32_t columns, bool transpose);
// Copy an FP16 DMA region on the CPU. The source and destination views must be disjoint.
int rknpu_repack_f16(int fd, rknpu_tensor_view dst, uint32_t dst_row, uint32_t dst_column,
        rknpu_tensor_view src, uint32_t src_row, uint32_t src_column, uint32_t rows, uint32_t columns, bool transpose);
// Host row-major FP16 inputs A[M,K], B[N,K]. The NPU writes F32 partials and the host sums them in F64.
// The sum is stored as F32, then converted if F16 output was requested.
int rknpu_matmul_f16_precise(int fd, int m, int k, int n, const void * input, const void * weights,
        void * output, rknpu_data_type output_type);
// Count must be positive and divisible by rows * 4 * max(1, channel_groups).
int rknpu_encode_i32(uint64_t * program, size_t capacity_words, uint32_t output, uint32_t a, uint32_t b,
        int count, rknpu_i32_opcode op, rknpu_i32_scale scale, unsigned rows, unsigned a_gap, unsigned b_gap,
        unsigned out_gap, rknpu_output_type output_type, int32_t cvt_offset, unsigned cvt_shift,
        unsigned relux_limit, unsigned channel_groups);
// FP16 encoders take 16-byte-aligned, disjoint DMA ranges on the submitting device.
// Activation uses contiguous binary16 data. elements includes padding to a multiple of eight, up to 32768.
int rknpu_encode_activation_f16(rknpu_command_buffer * commands, rknpu_activation kind, rknpu_buffer_view input,
        rknpu_buffer_view output, uint32_t elements);
// Global pool of an FP16 NC1HWC2 cube with C2 = 8. Height and width are at most 16 and output is a 1 x 1 cube.
// Average pooling requires at least two spatial elements.
int rknpu_encode_global_pool_f16(rknpu_command_buffer * commands, rknpu_pool_kind kind, rknpu_buffer_view input,
        rknpu_buffer_view output, uint32_t channels, uint32_t height, uint32_t width);
// Allocate reusable identity weights in a zero-initialized object. Release with rknpu_buffer_free.
int rknpu_init_f16_binary_weights(int fd, rknpu_buffer_object * weights);
// Operands use the same FP16 cube layout with C2 = 8 and 32 channels. Rows must be a multiple of four in [12, 1020].
// The output must be disjoint from both inputs. The two inputs may share a range.
int rknpu_encode_binary_f16(rknpu_command_buffer * commands, rknpu_f16_binary_op op, const rknpu_buffer_object * weights,
        rknpu_buffer_view a, rknpu_buffer_view b, rknpu_buffer_view output, uint32_t rows);
int rknpu_encode_f16_tensor_activation(rknpu_command_buffer * commands, rknpu_activation kind,
        rknpu_tensor_view input, rknpu_tensor_view output);
int rknpu_encode_f16_tensor_binary(rknpu_command_buffer * commands, rknpu_f16_binary_op op,
        const rknpu_buffer_object * weights, rknpu_tensor_view a, rknpu_tensor_view b, rknpu_tensor_view output);
// Cube input rows are spatial positions, with channels as columns. The output has one row.
int rknpu_encode_f16_tensor_pool(rknpu_command_buffer * commands, rknpu_pool_kind kind,
        rknpu_tensor_view input, rknpu_tensor_view output, uint32_t height, uint32_t width);
void rknpu_quantize_scale(float scale, unsigned * multiplier, unsigned * shift);

// Weight offsets are in elements. Column and channel indices are one-based.
int rknpu_weight_offset_i8(int width, int column, int channel);
int rknpu_weight_offset_i16(int width, int column, int channel);
int rknpu_weight_offset_f16(int width, int column, int channel);
int rknpu_matmul_i8(int fd, int m, int k, int n, const int8_t * input, const int8_t * weights, int32_t * output);

bool rknpu_i8_decode_supported(void);
rknpu_i8_ctx * rknpu_i8_ctx_create_decode(int threads);
rknpu_i8_ctx * rknpu_i8_ctx_create_prefill(int threads, int rows);
void rknpu_i8_ctx_free(rknpu_i8_ctx * ctx);
rknpu_i8_weights * rknpu_i8_weights_pack(rknpu_i8_ctx * ctx, int m, int k, int n, const int8_t * weights);
rknpu_i8_weights * rknpu_i8_weights_pack_gw(rknpu_i8_ctx * ctx, int m, int k, int n, const int8_t * weights, int group);
void rknpu_i8_weights_free(rknpu_i8_ctx * ctx, rknpu_i8_weights * weights);
int rknpu_matmul_i8_prepacked(rknpu_i8_ctx * ctx, int m, int k, int n, const int8_t * input,
        int32_t * output, rknpu_i8_weights * weights);
int rknpu_matmul_i8_groupwise_transposed(rknpu_i8_ctx * ctx, int m, int k, int n, const int8_t * input,
        const float * input_scales, const float * weight_scales, float * output, rknpu_i8_weights * weights);

bool rknpu_i4_decode_supported(void);
rknpu_i4_ctx * rknpu_i4_ctx_create_decode(void);
void rknpu_i4_ctx_free(rknpu_i4_ctx * ctx);
rknpu_i4_weights * rknpu_i4_weights_pack(rknpu_i4_ctx * ctx, int m, int k, int n, const int8_t * weights);
void rknpu_i4_weights_free(rknpu_i4_ctx * ctx, rknpu_i4_weights * weights);
int rknpu_matmul_i4_prepacked(rknpu_i4_ctx * ctx, int m, int k, int n, const int8_t * input,
        int32_t * output, rknpu_i4_weights * weights);

// FP16 data pointers refer to arrays of IEEE binary16 values.
bool rknpu_f16_stream_supported(void);
bool rknpu_f16_k_accumulation_enabled(void);
bool rknpu_f16_prepack_supported(void);
rknpu_f16_stream * rknpu_f16_stream_create(int threads);
void rknpu_f16_stream_free(rknpu_f16_stream * stream);
rknpu_f16_weights * rknpu_f16_weights_pack(rknpu_f16_stream * stream, int max_m, int k, int n,
        const void * weights, size_t * remaining);
void rknpu_f16_weights_free(rknpu_f16_stream * stream, rknpu_f16_weights * weights);
int rknpu_matmul_f16_stream(rknpu_f16_stream * stream, int m, int k, int n,
        const void * input, const void * weights, void * output);
int rknpu_matmul_f16_prepacked(rknpu_f16_stream * stream, int m, int k, int n,
        const void * input, void * output, rknpu_f16_weights * weights);

rknpu_f16_matmul_batch * rknpu_f16_matmul_batch_create(int fd);
void rknpu_f16_matmul_batch_free(rknpu_f16_matmul_batch * batch);
int rknpu_f16_matmul_batch_run(rknpu_f16_matmul_batch * batch, int m, int k, int n, int count,
        const void * const * inputs, const void * const * weights, void * const * outputs);
rknpu_f16_exp_batch * rknpu_f16_exp_batch_create(int fd);
void rknpu_f16_exp_batch_free(rknpu_f16_exp_batch * batch);
int rknpu_f16_exp_batch_run(rknpu_f16_exp_batch * batch, const void * input, void * output, int count);
bool rknpu_f16_exp_matmul_supported(void);
int rknpu_f16_exp_batch_matmul(rknpu_f16_exp_batch * batch, const void * input, rknpu_f16_matmul_batch * matmul,
        int rows, int keys, int columns, int heads, const void * const * values, void * const * outputs);

bool rknpu_pool_supported(void);
int rknpu_avg_pool_plan(int channels, int height, int width);
int rknpu_avg_pool_f16(int fd, int channels, int height, int width, const void * input, void * output);
int rknpu_max_pool_f16(int fd, int channels, int height, int width, const void * input, void * output);
int rknpu_min_pool_f16(int fd, int channels, int height, int width, const void * input, void * output);
int rknpu_activate_f16(int fd, rknpu_activation kind, const void * input, void * output, int count);
int rknpu_clip_f16(int fd, float lo, float hi, const void * input, void * output, int count);
int rknpu_add_f16(int fd, const void * a, const void * b, void * output, int count);
int rknpu_sub_f16(int fd, const void * a, const void * b, void * output, int count);
int rknpu_mul_f16(int fd, const void * a, const void * b, void * output, int count);
int rknpu_min_f16(int fd, const void * a, const void * b, void * output, int count);
int rknpu_max_f16(int fd, const void * a, const void * b, void * output, int count);

#ifdef __cplusplus
}
#endif

#endif
