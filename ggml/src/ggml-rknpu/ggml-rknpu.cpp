#include "ggml-rknpu.h"
#include "kernel/rknpu_api.h"
#include "rknpu-impl.h"
#include "kv-write.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"


#include <cstdlib>
#include <cstring>
#include <memory>

static constexpr const char * rknpu_name = "RKNPU";

bool rknpu_buffer::erase_prefill_weight(const void * data) {
    const auto found = prefill_weights.find(data);
    const bool erased_large = prefill_large_weights.erase(data) != 0;
    if (found == prefill_weights.end()) {
        return erased_large;
    }
    rknpu_i8_weights_free(prefill, found->second.weight.packed);
    prefill_weights.erase(found);
    return true;
}

bool rknpu_buffer::reclaim_prefill_weights() {
    if (qkv_weights.empty() || (prefill_weights.empty() && prefill_large_weights.empty())) {
        return false;
    }
    // Release a few entries at a time. Keep the other prefill packs for later requests.
    const size_t entries = std::min<size_t>(8, prefill_weights.size());
    for (size_t i = 0; i < entries; ++i) {
        erase_prefill_weight(prefill_weights.begin()->first);
    }
    if (entries == 0) {
        for (size_t i = 0; i < 8 && !prefill_large_weights.empty(); ++i) {
            prefill_large_weights.erase(prefill_large_weights.begin());
        }
    }
    return true;
}

void rknpu_buffer::clear_weights() {
    rknn_projections.clear();
    for (const auto & entry : w4_weights) {
        rknpu_i4_weights_free(npu4, entry.second.packed);
    }
    w4_weights.clear();
    for (auto & entry : weights) {
        rknpu_i8_weights_free(npu, entry.second.weight.packed);
    }
    weights.clear();
    for (auto & entry : w8a8_weights) {
        rknpu_i8_weights_free(npu, entry.second.weight.packed);
    }
    w8a8_weights.clear();
    for (auto & entry : output_weights) {
        rknpu_i8_weights_free(npu, entry.second.packed);
    }
    output_weights.clear();
    for (const auto & entry : prefill_weights) {
        rknpu_i8_weights_free(prefill, entry.second.weight.packed);
    }
    prefill_weights.clear();
    prefill_large_weights.clear();
    fp16_weights.clear();
    qkv_weights.clear();
    residual_weights.clear();
    fp16_resident_bytes = 0;
    fp16_output_resident = false;
}

void rknpu_buffer::invalidate_attention_weights(const ggml_tensor * tensor, size_t offset, size_t size) {
    if (!size) {
        return;
    }
    const uintptr_t start = reinterpret_cast<uintptr_t>(tensor->data) + offset;
    for (auto it = attention_weights.begin(); it != attention_weights.end();) {
        const uintptr_t weight_start = reinterpret_cast<uintptr_t>(it->first);
        const size_t weight_size = it->second.codes.size() + it->second.scales.size() * sizeof(ggml_fp16_t);
        if (start >= weight_start ? start - weight_start < weight_size : weight_start - start < size) {
            it = attention_weights.erase(it);
        } else {
            ++it;
        }
    }
}

rknpu_buffer::~rknpu_buffer() {
    clear_weights();
    if (qkv_fd >= 0) {
        rknpu_buffer_free(qkv_fd, &residual_output);
        rknpu_buffer_free(qkv_fd, &residual_input);
        rknpu_buffer_free(qkv_fd, &prefill_commands);
        rknpu_buffer_free(qkv_fd, &prefill_output);
        rknpu_buffer_free(qkv_fd, &prefill_input);
        rknpu_buffer_free(qkv_fd, &qkv_output);
        rknpu_buffer_free(qkv_fd, &qkv_input);
        rknpu_device_close(qkv_fd);
    }
    if (fp16_stream) rknpu_f16_stream_free(fp16_stream);
    if (npu4) rknpu_i4_ctx_free(npu4);
    if (prefill) {
        rknpu_i8_ctx_free(prefill);
    }
    if (npu) {
        rknpu_i8_ctx_free(npu);
    }
}

static ggml_backend_buffer_type_t rknpu_buft(ggml_backend_dev_t dev);

#ifdef GGML_RKNPU_RKNN
static bool rknpu_split_weights_on_load(ggml_backend_buffer_t buffer) {
    return rknpu_w8a8_enabled() && !rknpu_fp16_matmul_enabled() &&
            ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}
#endif

static ggml_backend_buffer_t rknpu_buffer_wrap(ggml_backend_buffer_type_t buft, ggml_backend_buffer_t host, bool mapped) {
    if (!host) {
        return nullptr;
    }
    auto context = std::make_unique<rknpu_buffer>();
    context->host.reset(host);
    context->mapped = mapped;

    static const auto iface = [] {
        ggml_backend_buffer_i iface = {};
        iface.free_buffer = [](ggml_backend_buffer_t buffer) {
            delete static_cast<rknpu_buffer *>(buffer->context);
        };
        iface.get_base = [](ggml_backend_buffer_t buffer) {
            return ggml_backend_buffer_get_base(static_cast<rknpu_buffer *>(buffer->context)->host.get());
        };
#ifdef GGML_RKNPU_RKNN
        iface.init_tensor = [](ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
            auto & context = *static_cast<rknpu_buffer *>(buffer->context);
            if (context.mapped && rknpu_split_weights_on_load(buffer)) {
                const std::lock_guard<std::mutex> lock(context.mutex);
                context.split_attention_weight(tensor);
            }
            return GGML_STATUS_SUCCESS;
        };
#endif
        iface.set_tensor = [](ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
            auto & context = *static_cast<rknpu_buffer *>(buffer->context);
            std::lock_guard<std::mutex> lock(context.mutex);
            context.clear_weights();
            context.invalidate_attention_weights(tensor, offset, size);
            rknpu_kv_invalidate(buffer, tensor);
            std::memcpy(static_cast<char *>(tensor->data) + offset, data, size);
#ifdef GGML_RKNPU_RKNN
            if (offset == 0 && size == ggml_nbytes(tensor) && rknpu_split_weights_on_load(buffer)) {
                context.split_attention_weight(tensor);
            }
#endif
        };
        iface.memset_tensor = [](ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
            auto & context = *static_cast<rknpu_buffer *>(buffer->context);
            std::lock_guard<std::mutex> lock(context.mutex);
            context.clear_weights();
            context.invalidate_attention_weights(tensor, offset, size);
            rknpu_kv_invalidate(buffer, tensor);
            std::memset(static_cast<char *>(tensor->data) + offset, value, size);
        };
        iface.get_tensor = [](ggml_backend_buffer_t, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
            std::memcpy(data, static_cast<const char *>(tensor->data) + offset, size);
        };
        iface.clear = [](ggml_backend_buffer_t buffer, uint8_t value) {
            auto & context = *static_cast<rknpu_buffer *>(buffer->context);
            std::lock_guard<std::mutex> lock(context.mutex);
            context.clear_weights();
            context.attention_weights.clear();
            ++context.kv_clear_generation;
            ggml_backend_buffer_clear(context.host.get(), value);
        };
        return iface;
    }();

    return ggml_backend_buffer_init(buft, iface, context.release(), ggml_backend_buffer_get_size(host));
}

static ggml_backend_buffer_type_t rknpu_buft(ggml_backend_dev_t dev) {
    static const auto iface = [] {
        ggml_backend_buffer_type_i iface = {};
        iface.get_name = [](ggml_backend_buffer_type_t) { return rknpu_name; };
        iface.alloc_buffer = [](ggml_backend_buffer_type_t buft, size_t size) {
            return rknpu_buffer_wrap(buft, ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size), false);
        };
        iface.get_alignment = [](ggml_backend_buffer_type_t) {
            return ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
        };
        iface.is_host = [](ggml_backend_buffer_type_t) { return true; };
        return iface;
    }();
    static ggml_backend_buffer_type buft = { iface, dev, nullptr };
    return &buft;
}

static bool rknpu_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    if (ggml_op_is_empty(op->op)) {
        return true;
    }
    if (op->op == GGML_OP_FLASH_ATTN_EXT) {
        return rknpu_supports_flash_attn(op);
    }
    if (op->op == GGML_OP_GLU) {
        return rknpu_supports_swiglu(op);
    }
    if (op->op == GGML_OP_ADD || op->op == GGML_OP_MUL) {
        return rknpu_supports_binary(op);
    }
    if (op->op == GGML_OP_ROPE) {
        return rknpu_supports_rope(op);
    }
    if (op->op == GGML_OP_RMS_NORM) {
        return rknpu_supports_rms_norm(op);
    }
    if (op->op == GGML_OP_GET_ROWS) {
        return rknpu_supports_get_rows(op);
    }
    if (op->op == GGML_OP_ARGMAX) {
        return rknpu_supports_argmax(op);
    }
    if (op->op != GGML_OP_MUL_MAT) {
        return false;
    }
    return rknpu_supports_mul_mat(rknpu_buft(dev), op);
}

static ggml_backend_t rknpu_init(ggml_backend_dev_t dev, const char *) {
    static ggml_guid guid = { 0x5d, 0xe1, 0xa3, 0xc2, 0x5e, 0x70, 0x49, 0xa6, 0x82, 0x48, 0x64, 0x28, 0xe9, 0x90, 0x5b, 0xda };
    static const auto iface = [] {
        ggml_backend_i iface = {};
        iface.get_name = [](ggml_backend_t) { return rknpu_name; };
        iface.free = [](ggml_backend_t backend) {
            delete static_cast<rknpu_flash_context *>(backend->context);
            delete backend;
        };
        iface.graph_optimize = [](ggml_backend_t backend, ggml_cgraph * graph, ggml_backend_graph_optimize_params *) {
            rknpu_reorder_projections(backend->device, graph);
        };
        iface.graph_compute = [](ggml_backend_t backend, ggml_cgraph * graph) {
            const bool w8a8 = rknpu_w8a8_enabled();
            const char * strict_value = std::getenv("GGML_RKNPU_STRICT");
            const bool strict = strict_value && std::strcmp(strict_value, "1") == 0;
            auto & context = *static_cast<rknpu_flash_context *>(backend->context);
            const int n_nodes = ggml_graph_n_nodes(graph);
            for (int index = 0; index < n_nodes; ++index) {
                auto * node = ggml_graph_node(graph, index);
                if (ggml_op_is_empty(node->op)) {
                    continue;
                }
                if (strict && ggml_is_empty(node)) {
                    continue;
                }
                if (!rknpu_supports_op(backend->device, node)) {
                    return GGML_STATUS_FAILED;
                }
                if (node->op == GGML_OP_MUL_MAT && rknpu_fp16_matmul_enabled()) {
                    if (context.fd < 0) {
                        context.fd = rknpu_device_open();
                    }
                    if (context.fd < 0 || !rknpu_mul_mat_fp16(context.fd, node)) {
                        GGML_LOG_ERROR("%s: RKNPU FP16 matmul failed for %s\n", __func__, node->name);
                        return GGML_STATUS_FAILED;
                    }
                    continue;
                }
#ifdef GGML_RKNPU_RKNN
                if (w8a8 && node->op == GGML_OP_MUL_MAT && rknpu_supports_rknn_qkvo(node)) {
                    ggml_tensor * ops[3] = { node };
                    int count = 1;
                    if (!rknpu_w8a8_attention_output(node->src[0])) {
                        const int candidates = rknpu_w8a8_group(backend->device, graph, index, ops);
                        if (rknpu_is_attention_group(ops, candidates)) {
                            count = candidates;
                        } else if (candidates == 3 && rknpu_is_attention_group(ops, 2)) {
                            count = 2;
                        }
                    }
                    const bool direct_decode = node->src[1]->ne[1] == 1 && node->src[0]->ne[0] == 2048 &&
                            rknpu_submit_parallel_supported();
                    if (!(direct_decode && rknpu_mul_mat_w8a8(ops, count, false)) &&
                            !rknpu_mul_mat_rknn(ops, count)) {
                        GGML_LOG_ERROR("%s: RKNN QKVO matmul failed for %s\n", __func__, node->src[0]->name);
                        return GGML_STATUS_FAILED;
                    }
                    index += count - 1;
                    continue;
                }
#endif
                if (node->op == GGML_OP_FLASH_ATTN_EXT) {
                    const char * extended = std::getenv("GGML_RKNPU_FLASH_ATTN");
                    const char * fp16 = std::getenv("GGML_RKNPU_FLASH_ATTN_FP16");
                    if (strict && fp16 && std::strcmp(fp16, "1") == 0 && (!extended || std::strcmp(extended, "1") != 0)) {
                        GGML_LOG_ERROR("%s: GGML_RKNPU_STRICT requires GGML_RKNPU_FLASH_ATTN=1\n", __func__);
                        return GGML_STATUS_FAILED;
                    }
                    if (!rknpu_flash_attn(context, node)) {
                        GGML_LOG_ERROR("%s: RKNPU flash attention failed for %s\n", __func__, node->name);
                        return GGML_STATUS_FAILED;
                    }
                    continue;
                }
                if (strict && node->op == GGML_OP_MUL_MAT) {
                    GGML_LOG_ERROR("%s: GGML_RKNPU_STRICT requires GGML_RKNPU_FP16_MATMUL=1\n", __func__);
                    return GGML_STATUS_FAILED;
                }
                if (node->op != GGML_OP_MUL_MAT) {
                    if (context.fd < 0) {
                        context.fd = rknpu_device_open();
                    }
                    if (context.fd < 0) {
                        return GGML_STATUS_FAILED;
                    }
                    bool ok = false;
                    switch (node->op) {
                        case GGML_OP_ADD:      ok = rknpu_add(context.fd, node); break;
                        case GGML_OP_MUL:      ok = rknpu_mul(context.fd, node); break;
                        case GGML_OP_GLU:      ok = rknpu_swiglu(context.fd, node); break;
                        case GGML_OP_ROPE:     ok = rknpu_rope(context.fd, context.rope, node); break;
                        case GGML_OP_RMS_NORM: ok = rknpu_rms_norm(context.fd, node); break;
                        case GGML_OP_GET_ROWS: ok = rknpu_get_rows(context.fd, node); break;
                        case GGML_OP_ARGMAX:   ok = rknpu_argmax(context.fd, node); break;
                        default: break;
                    }
                    if (!ok) {
                        GGML_LOG_ERROR("%s: RKNPU %s failed for %s\n", __func__, ggml_op_desc(node), node->name);
                        return GGML_STATUS_FAILED;
                    }
                    continue;
                }
                if (w8a8 && rknpu_w8a8_output(node->src[0])) {
                    if (!rknpu_mul_mat_output(node)) {
                        return GGML_STATUS_FAILED;
                    }
                    continue;
                }
                if (node->src[1]->ne[1] > 1) {
                    ggml_tensor * ops[3] = {node};
                    const int count = rknpu_w8a8_down(node->src[0]) || rknpu_w8a8_attention_output(node->src[0]) ? 1 :
                            rknpu_w8a8_group(backend->device, graph, index, ops);
                    if (!rknpu_mul_mat_prefill(ops, count)) {
                        return GGML_STATUS_FAILED;
                    }
                    index += count - 1;
                    continue;
                }
                if (w8a8) {
                    ggml_tensor * ops[3] = { node };
                    const bool residual = rknpu_w8a8_down(node->src[0]);
                    const bool single = residual || rknpu_w8a8_attention_output(node->src[0]);
                    const int count = single ? 1 : rknpu_w8a8_group(backend->device, graph, index, ops);
                    if (rknpu_is_attention_group(ops, count)) {
                        ggml_tensor * rotations[2];
                        const int rope_end = count == 3 ? rknpu_find_rope_pair(graph, index + count, ops, rotations) : -1;
                        if (count == 3 && rope_end < 0 && rknpu_mul_mat_w8a8(ops, count, false)) {
                            index += count - 1;
                            continue;
                        }
                        if (rope_end >= 0 && context.fd < 0) {
                            context.fd = rknpu_device_open();
                        }
                        const bool shared_input = rope_end >= 0 && context.fd >= 0 &&
                                rknpu_prepare_rope_pair(context.fd, context.rope_pair, rotations);
                        auto * rope_input = shared_input ? static_cast<_Float16 *>(context.rope_pair.input.ptr) : nullptr;
                        if (!rknpu_mul_mat_attention(ops, count, rope_input)) {
                            for (int i = 0; i < count; ++i) {
                                if (!rknpu_mul_mat(ops[i])) {
                                    return GGML_STATUS_FAILED;
                                }
                            }
                        } else if (shared_input) {
                            if (!rknpu_compute_rope_pair(context.fd, context.rope_pair, rotations)) {
                                return GGML_STATUS_FAILED;
                            }
                            index = rope_end;
                            continue;
                        }
                        index += count - 1;
                        continue;
                    }
                    if ((count > 1 || single) && rknpu_mul_mat_w8a8(ops, count, residual)) {
                        index += count - 1;
                        continue;
                    }
                }
                if (!rknpu_mul_mat(node)) {
                    return GGML_STATUS_FAILED;
                }
            }
            return GGML_STATUS_SUCCESS;
        };
        return iface;
    }();
    return new ggml_backend{ &guid, iface, dev, new rknpu_flash_context };
}

static ggml_backend_dev_t rknpu_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);
    static constexpr const char * description = "Rockchip RK3588 NPU (direct RKNPU DRM)";
    static const auto iface = [] {
        ggml_backend_device_i iface = {};
        iface.get_name = [](ggml_backend_dev_t) { return rknpu_name; };
        iface.get_description = [](ggml_backend_dev_t) { return description; };
        iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_IGPU; };
        iface.get_memory = [](ggml_backend_dev_t, size_t * free, size_t * total) { *free = *total = 0; };
        iface.get_props = [](ggml_backend_dev_t, ggml_backend_dev_props * props) {
            *props = {};
            props->name = rknpu_name;
            props->description = description;
            props->type = GGML_BACKEND_DEVICE_TYPE_IGPU;
            props->caps.buffer_from_host_ptr = true;
        };
        iface.init_backend = rknpu_init;
        iface.get_buffer_type = rknpu_buft;
        iface.buffer_from_host_ptr = [](ggml_backend_dev_t dev, void * ptr, size_t size, size_t) {
            return rknpu_buffer_wrap(rknpu_buft(dev), ggml_backend_cpu_buffer_from_ptr(ptr, size), true);
        };
        iface.supports_op = rknpu_supports_op;
        iface.supports_buft = [](ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
            return ggml_backend_buft_is_host(buft);
        };
        return iface;
    }();
    static ggml_backend_device device = { iface, reg, nullptr };
    return &device;
}

rknpu_buffer * rknpu_kv_buffer(ggml_backend_buffer_t buffer) {
    if (!buffer || buffer->buft != rknpu_buft(nullptr)) {
        return nullptr;
    }
    return static_cast<rknpu_buffer *>(buffer->context);
}

static int rknpu_score() {
    const int fd = rknpu_device_open();
    if (fd < 0) {
        return 0;
    }
    rknpu_device_close(fd);
    return 1;
}

ggml_backend_reg_t ggml_backend_rknpu_reg(void) {
    static ggml_backend_reg reg = {
        GGML_BACKEND_API_VERSION,
        {
            [](ggml_backend_reg_t) { return rknpu_name; },
            [](ggml_backend_reg_t) -> size_t { return 1; },
            rknpu_get_device,
            [](ggml_backend_reg_t, const char * name) -> void * {
                if (std::strcmp(name, "ggml_backend_graph_reorder") == 0) {
                    return reinterpret_cast<void *>(+[](ggml_backend_t backend, ggml_cgraph * graph) {
                        rknpu_reorder_projections(backend->device, graph, true);
                    });
                }
                if (std::strcmp(name, "ggml_backend_graph_begin") == 0) {
                    return reinterpret_cast<void *>(+[](ggml_backend_t backend, const ggml_cgraph * graph) {
                        rknpu_kv_graph_begin(rknpu_buft(backend->device), graph);
                    });
                }
                return nullptr;
            },
        },
        nullptr,
    };
    return rknpu_score() ? &reg : nullptr;
}

GGML_BACKEND_DL_IMPL(ggml_backend_rknpu_reg)
GGML_BACKEND_DL_SCORE_IMPL(rknpu_score)
