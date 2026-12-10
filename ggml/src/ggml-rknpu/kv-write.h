#pragma once

#include "ggml-backend.h"

bool rknpu_supports_kv_write(const ggml_tensor * op);
bool rknpu_kv_set_rows(ggml_tensor * op);
