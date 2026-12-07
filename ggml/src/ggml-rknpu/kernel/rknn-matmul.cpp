#include "rknn-matmul.h"

#include <rknn_matmul_api.h>

#include <array>
#include <cstring>
#include <memory>

static constexpr std::array<int, 10> row_tiles{1, 2, 4, 8, 16, 32, 64, 128, 256, 512};

struct rknpu_rknn_matmul {
    rknn_matmul_ctx context{};
    bool initialized = false;
    int k;
    int weight_k_block, weight_n_block;
    std::array<rknn_matmul_shape, row_tiles.size()> shapes{};
    std::array<rknn_matmul_io_attr, row_tiles.size()> attributes{};
    rknn_tensor_mem * a = nullptr;
    rknn_tensor_mem * b = nullptr;
    rknn_tensor_mem * c = nullptr;

    ~rknpu_rknn_matmul() {
        if (!initialized) {
            return;
        }
        for (auto * memory : {a, b, c}) {
            if (memory) {
                rknn_destroy_mem(context, memory);
            }
        }
        rknn_matmul_destroy(context);
    }

    bool ensure(rknn_tensor_mem * & memory, uint32_t size) {
        if (memory && memory->size >= size) {
            return true;
        }
        auto * replacement = rknn_create_mem(context, size);
        if (!replacement) {
            return false;
        }
        if (memory) {
            rknn_destroy_mem(context, memory);
        }
        memory = replacement;
        return true;
    }
};

rknpu_rknn_matmul * rknpu_rknn_matmul_create(int k, int n) {
    if (k <= 0 || k > 10240 || k % 32 || n <= 0 || n > 16384 || n % 32) {
        return nullptr;
    }
    auto matmul = std::make_unique<rknpu_rknn_matmul>();
    matmul->k = k;
    for (size_t i = 0; i < row_tiles.size(); ++i) {
        matmul->shapes[i] = {row_tiles[i], k, n};
    }
    rknn_matmul_info info{};
    info.type = RKNN_INT8_MM_INT8_TO_INT32;
    info.B_layout = RKNN_MM_LAYOUT_NATIVE;
    info.AC_layout = RKNN_MM_LAYOUT_NORM;
    if (rknn_matmul_create_dynamic_shape(&matmul->context, &info, row_tiles.size(), matmul->shapes.data(),
            matmul->attributes.data()) != RKNN_SUCC) {
        return nullptr;
    }
    matmul->initialized = true;

    const auto & weights = matmul->attributes.front().B;
    if (weights.type != RKNN_TENSOR_INT8 || weights.n_dims != 4 ||
            uint64_t(weights.dims[0]) * weights.dims[2] != unsigned(n) ||
            uint64_t(weights.dims[1]) * weights.dims[3] != unsigned(k) ||
            weights.size != uint32_t(k * n)) {
        return nullptr;
    }
    for (size_t i = 0; i < row_tiles.size(); ++i) {
        const auto & attr = matmul->attributes[i];
        if (attr.B.n_dims != 4 || attr.B.size != weights.size || attr.B.type != weights.type ||
                std::memcmp(attr.B.dims, weights.dims, 4 * sizeof(weights.dims[0])) != 0 ||
                attr.A.type != RKNN_TENSOR_INT8 || attr.C.type != RKNN_TENSOR_INT32 ||
                attr.A.n_dims != 2 || attr.C.n_dims != 2 ||
                attr.A.dims[0] != unsigned(row_tiles[i]) || attr.A.dims[1] != unsigned(k) ||
                attr.C.dims[0] != unsigned(row_tiles[i]) || attr.C.dims[1] != unsigned(n) ||
                attr.A.size != uint32_t(row_tiles[i] * k) || attr.C.size != row_tiles[i] * n * sizeof(int32_t)) {
            return nullptr;
        }
    }
    matmul->weight_n_block = weights.dims[2];
    matmul->weight_k_block = weights.dims[3];
    if (!matmul->ensure(matmul->b, weights.size)) {
        return nullptr;
    }
    return matmul.release();
}

void rknpu_rknn_matmul_free(rknpu_rknn_matmul * matmul) {
    delete matmul;
}

void rknpu_rknn_matmul_pack_row(rknpu_rknn_matmul * matmul, int column, const int8_t * codes) {
    const int block_n = matmul->weight_n_block, block_k = matmul->weight_k_block;
    auto * packed = static_cast<int8_t *>(matmul->b->virt_addr);
    // B uses [N / block_n, K / block_k, block_n, block_k].
    for (int k = 0; k < matmul->k; k += block_k) {
        const size_t offset = size_t(column / block_n) * block_n * matmul->k +
                size_t(k) * block_n + (column % block_n) * block_k;
        std::memcpy(packed + offset, codes + k, block_k);
    }
}

const int32_t * rknpu_rknn_matmul_run(rknpu_rknn_matmul * matmul, int rows, const int8_t * input) {
    if (!matmul || !input || rows <= 0 || rows > row_tiles.back()) {
        return nullptr;
    }
    size_t index = 0;
    while (row_tiles[index] < rows) {
        ++index;
    }
    auto & attr = matmul->attributes[index];
    if (!matmul->ensure(matmul->a, attr.A.size) || !matmul->ensure(matmul->c, attr.C.size) ||
            rknn_matmul_set_dynamic_shape(matmul->context, &matmul->shapes[index]) != RKNN_SUCC) {
        return nullptr;
    }
    auto * data = static_cast<int8_t *>(matmul->a->virt_addr);
    const size_t live_bytes = size_t(rows) * matmul->k;
    std::memcpy(data, input, live_bytes);
    std::memset(data + live_bytes, 0, attr.A.size - live_bytes);
    if (rknn_matmul_set_io_mem(matmul->context, matmul->a, &attr.A) != RKNN_SUCC ||
            rknn_matmul_set_io_mem(matmul->context, matmul->b, &attr.B) != RKNN_SUCC ||
            rknn_matmul_set_io_mem(matmul->context, matmul->c, &attr.C) != RKNN_SUCC ||
            rknn_matmul_run(matmul->context) != RKNN_SUCC) {
        return nullptr;
    }
    return static_cast<const int32_t *>(matmul->c->virt_addr);
}
