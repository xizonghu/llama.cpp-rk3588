#pragma once

#include "kernel/rknpu_api.h"


#include <algorithm>
#include <array>
#include <cstdint>

enum class rknpu_i32_op {
    maximum = RKNPU_I32_MAXIMUM,
    minimum = RKNPU_I32_MINIMUM,
    add = RKNPU_I32_ADD,
    subtract = RKNPU_I32_SUBTRACT,
    multiply = RKNPU_I32_MULTIPLY,
    multiply_shift = RKNPU_I32_MULTIPLY_SHIFT,
};

using rknpu_i32_program = std::array<uint64_t, RKNPU_I32_PROGRAM_WORDS>;

inline bool rknpu_i32_encode(rknpu_i32_program & regs, uint32_t output, uint32_t a, uint32_t b, int count, rknpu_i32_op op, rknpu_i32_scale scale,
        unsigned rows = 1, unsigned a_gap = 0, unsigned b_gap = 0, unsigned out_gap = 0,
        rknpu_output_type output_type = RKNPU_OUTPUT_I32, int32_t cvt_offset = 0, unsigned cvt_shift = 0,
        unsigned relux_limit = 0, unsigned channel_groups = 0) {
    return rknpu_encode_i32(regs.data(), regs.size(), output, a, b, count, static_cast<rknpu_i32_opcode>(op), scale,
            rows, a_gap, b_gap, out_gap, output_type, cvt_offset, cvt_shift, relux_limit, channel_groups) == 0;
}

// INT32 uses the same precision in the DPU and its DMA reader. The second
// operand of multiply uses the low signed 16 bits of each INT32 element.
template <size_t Rows>
inline bool rknpu_i32_ew(int fd, rknpu_buffer_object & commands, uint32_t data_handle, uint32_t output, uint32_t a,
        uint32_t b, int count, rknpu_i32_op op, const std::array<rknpu_i32_scale, Rows> & scales) {
    const bool common_scale = std::all_of(scales.begin() + 1, scales.end(), [&](rknpu_i32_scale scale) {
        return scale.multiplier == scales[0].multiplier && scale.shift == scales[0].shift;
    });
    const size_t task_count = common_scale ? 1 : Rows;
    const size_t row_bytes = count * sizeof(int32_t);
    if (common_scale) count *= Rows;
    constexpr uint32_t command_words = RKNPU_I32_PROGRAM_WORDS;
    const size_t command_stride = rknpu_chain_words(command_words);
    const bool chained = task_count > 1 && rknpu_chain_enabled();
    if (rknpu_buffer_ensure(fd, &commands, task_count * command_stride * sizeof(uint64_t)) < 0 ||
            rknpu_buffer_begin_cpu(fd, &commands, 1, 0)) return false;
    std::array<rknpu_task, Rows> tasks;
    for (size_t row = 0; row < task_count; ++row) {
        const size_t offset = row * row_bytes;
        rknpu_i32_program regs;
        if (!rknpu_i32_encode(regs, output + offset, a + offset, b + offset, count, op, scales[row]) ||
                rknpu_chain_pack(chained, &commands, &tasks[row], row, row + 1 == task_count, regs.data(), command_words, command_stride)) {
            rknpu_buffer_end_cpu(fd, &commands);
            return false;
        }
    }

    const bool valid = !chained || rknpu_chain_verify(&commands, tasks.data(), task_count) == 0;
    if (rknpu_buffer_end_cpu(fd, &commands) || !valid) return false;
    return rknpu_submit_tasks(fd, tasks.data(), task_count, &commands.handle, 1, &data_handle, 1,
            chained ? RKNPU_SUBMIT_CHAINED : 0) == 0;
}
