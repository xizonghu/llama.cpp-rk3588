#include "binary.h"


bool rknpu_mul(int fd, ggml_tensor * op) {
    return rknpu_binary(fd, op, rknpu_mul_f16);
}
