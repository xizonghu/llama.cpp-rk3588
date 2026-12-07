find_package(Threads REQUIRED)

add_library(rknpu-kernel OBJECT
    device.cpp
    fp16.cpp
    int32_ew.cpp
    matmul.cpp
    runtime/npu_regcmd.c
    runtime/rknpu_provider.c
    runtime/rocket_activation.c
    runtime/rocket_affinity.c
    runtime/rocket_chain.c
    runtime/rocket_fanout.c
    runtime/rocket_hw_profile.c
    runtime/rocket_log.c
    runtime/rocket_matmul.c
    runtime/rocket_op.c
    runtime/rocket_pool.c
    runtime/rocket_prepacked.c
    runtime/rocket_prepacked_int4.c
    runtime/rocket_prepacked_int8.c
    runtime/rocket_reduce.c
    runtime/rocket_sysfs.c)
set_target_properties(rknpu-kernel PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(rknpu-kernel PRIVATE c_std_11 cxx_std_17)
target_include_directories(rknpu-kernel SYSTEM PRIVATE runtime)
# Preserve the runtime's C build flags. The encoders use the GNU _Float16 extension.
target_compile_options(rknpu-kernel PRIVATE
    $<$<COMPILE_LANG_AND_ID:C,GNU,Clang>:-O2;-Wno-pedantic;-Wno-missing-prototypes>)
target_link_libraries(rknpu-kernel PRIVATE Threads::Threads m)

set(GGML_RKNPU_RKNN_SDK "" CACHE PATH "RKNN SDK directory for QKVO matmul")
if (GGML_RKNPU_RKNN_SDK)
    set(RKNN_RUNTIME_LIBRARY "${GGML_RKNPU_RKNN_SDK}/lib/librknnrt.so")
    if (NOT EXISTS "${GGML_RKNPU_RKNN_SDK}/include/rknn_matmul_api.h" OR NOT EXISTS "${RKNN_RUNTIME_LIBRARY}")
        message(FATAL_ERROR "GGML_RKNPU_RKNN_SDK needs include/rknn_matmul_api.h and lib/librknnrt.so")
    endif()
    target_sources(rknpu-kernel PRIVATE rknn-matmul.cpp)
    target_include_directories(rknpu-kernel SYSTEM PRIVATE "${GGML_RKNPU_RKNN_SDK}/include")
    target_link_libraries(rknpu-kernel PRIVATE "${RKNN_RUNTIME_LIBRARY}")
endif()
