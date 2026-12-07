#pragma once

#include <cstdint>

struct rknpu_rknn_matmul;

rknpu_rknn_matmul * rknpu_rknn_matmul_create(int k, int n);
void rknpu_rknn_matmul_free(rknpu_rknn_matmul * matmul);
void rknpu_rknn_matmul_pack_row(rknpu_rknn_matmul * matmul, int column, const int8_t * codes);
const int32_t * rknpu_rknn_matmul_run(rknpu_rknn_matmul * matmul, int rows, const int8_t * input);
