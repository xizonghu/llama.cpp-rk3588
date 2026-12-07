if (NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT GGML_SYSTEM_ARCH STREQUAL "ARM" OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "GGML_RKNPU requires AArch64 Linux")
endif()

add_subdirectory(kernel)

ggml_add_backend_library(ggml-rknpu ggml-rknpu.cpp add.cpp argmax.cpp flash_attn.cpp flash_attn_i8.cpp get_rows.cpp kv-write.cpp mul.cpp mul_mat.cpp mul_mat_qkv.cpp rms_norm.cpp rope.cpp swiglu.cpp)
set_source_files_properties(flash_attn.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+fp16")
target_link_libraries(ggml-rknpu PRIVATE rknpu-kernel)
if (GGML_RKNPU_RKNN_SDK)
    target_sources(ggml-rknpu PRIVATE mul_mat_rknn.cpp)
    target_compile_definitions(ggml-rknpu PRIVATE GGML_RKNPU_RKNN)
endif()
