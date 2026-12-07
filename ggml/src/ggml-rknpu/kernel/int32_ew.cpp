#include "rknpu_api.h"

#include <npu_hw.h>

#include <algorithm>
#include <array>
#include <cerrno>

int rknpu_encode_i32(uint64_t * program, size_t capacity_words, uint32_t output, uint32_t a, uint32_t b,
        int count, rknpu_i32_opcode op, rknpu_i32_scale scale, unsigned rows, unsigned a_gap, unsigned b_gap,
        unsigned out_gap, rknpu_output_type output_type, int32_t cvt_offset, unsigned cvt_shift,
        unsigned relux_limit, unsigned channel_groups) {
    if (!program) return -EINVAL;
    if (capacity_words < RKNPU_I32_PROGRAM_WORDS) return -ENOSPC;
    if (count <= 0 || !rows || rows > 8192 || channel_groups > 2048 ||
            a_gap > 8191 || b_gap > 8191 || out_gap > 8191 ||
            op < RKNPU_I32_MAXIMUM || op > RKNPU_I32_MULTIPLY_SHIFT ||
            (output_type != RKNPU_OUTPUT_I16 && output_type != RKNPU_OUTPUT_I32)) return -EINVAL;
    constexpr uint32_t rdma = NPU_TARGET_DPU_RDMA | NPU_REG_WRITE;
    constexpr uint32_t precision = PREC_INT32;
    const uint32_t out_precision = output_type == RKNPU_OUTPUT_I16 ? PREC_INT16 : PREC_INT32;
    const unsigned channels = 4 * std::max(1u, channel_groups);
    const unsigned row_group = channels * rows;
    if (unsigned(count) % row_group) return -EINVAL;
    const uint32_t width = unsigned(count) / row_group;
    if (width > 8192) return -EINVAL;
    const uint32_t stride = (width + out_gap) * rows * 16;
    uint32_t ew = (1u << 28) | (3u << 22) | (1u << 9) | (1u << 8) | (1u << 7) | (1u << 6);
    const bool shift_product = op == RKNPU_I32_MULTIPLY_SHIFT;
    if (op == RKNPU_I32_MULTIPLY || shift_product) {
        ew |= 1u << 2;
    } else {
        const unsigned alu = op == RKNPU_I32_SUBTRACT ? 4 : static_cast<unsigned>(op);
        ew |= alu << 16;
        if (op == RKNPU_I32_MAXIMUM || op == RKNPU_I32_MINIMUM) ew |= 1u << 21;
    }
    if (relux_limit) ew = (ew & ~(1u << 9)) | (1u << 10);
    if (channel_groups) ew &= ~(1u << 28);
    const std::array regs{
        REGCMD(TARGET_DPU, 0x4004, 0xe),                         // DPU_S_POINTER
        REGCMD(rdma, 0x5004, 0xe),                               // RDMA_S_POINTER
        REGCMD(rdma, 0x501c, 1),                                 // Disable BRDMA
        REGCMD(rdma, 0x5028, 1),                                 // Disable NRDMA
        REGCMD(TARGET_DPU, 0x400c, (15u << 5) | (2u << 1) | 1u), // FEATURE_MODE_CFG
        // Shift both signs in the EW stage while the product is still wide.
        REGCMD(TARGET_DPU, 0x4010, (out_precision << 29) | (precision << 26) | precision |
                (shift_product ? scale.shift << 16 : 0)),
        REGCMD(TARGET_DPU, 0x4020, output),
        REGCMD(TARGET_DPU, 0x4024, stride),
        REGCMD(TARGET_DPU, 0x4030, width - 1),
        REGCMD(TARGET_DPU, 0x4034, rows - 1),
        REGCMD(TARGET_DPU, 0x4038, out_gap | (out_gap << 16)),
        REGCMD(TARGET_DPU, 0x403c, ((channels - 1) << 16) | (channels - 1)),
        REGCMD(TARGET_DPU, 0x4040, 0x53),                        // BS_CFG
        REGCMD(TARGET_DPU, 0x4044, 0),
        REGCMD(TARGET_DPU, 0x4048, 0),
        REGCMD(TARGET_DPU, 0x4050, 2),
        REGCMD(TARGET_DPU, 0x4054, 0),
        REGCMD(TARGET_DPU, 0x4058, channels - 1),
        REGCMD(TARGET_DPU, 0x405c, ((rows - 1) << 16) | (width - 1)),
        REGCMD(TARGET_DPU, 0x4060, 0x53),                        // BN_CFG
        REGCMD(TARGET_DPU, 0x4070, ew),
        REGCMD(TARGET_DPU, relux_limit ? 0x407c : 0x4074, relux_limit),
        REGCMD(TARGET_DPU, 0x4078, shift_product ? (scale.shift << 22) | 1 : 1),
        REGCMD(TARGET_DPU, 0x4080, uint32_t(cvt_offset)),
        REGCMD(TARGET_DPU, 0x4084, scale.multiplier),
        REGCMD(TARGET_DPU, 0x4088, shift_product ? cvt_shift : scale.shift),
        REGCMD(TARGET_DPU, 0x40c0, stride),
        REGCMD(TARGET_DPU, 0x40c4, 0),
        REGCMD(rdma, 0x500c, width - 1),
        REGCMD(rdma, 0x5010, (b_gap << 16) | (rows - 1)),
        REGCMD(rdma, 0x5014, channels - 1),
        REGCMD(rdma, 0x5018, a),
        REGCMD(rdma, 0x5034, (channel_groups ? 0 : 1u << 30) | (3u << 2)),
        REGCMD(rdma, 0x5038, b),
        REGCMD(rdma, 0x5040, channel_groups ? 16 : (width + b_gap) * rows * 16),
        REGCMD(rdma, 0x5048, a_gap << 19),
        REGCMD(rdma, 0x504c, 0),
        REGCMD(rdma, 0x506c, 0),
        REGCMD(rdma, 0x5044, (precision << 15) | (15u << 11) | (precision << 5) | 1),
        REGCMD(rdma, 0x5068, 0x01010101),
        REGCMD(TARGET_NONE, 0, 0),
        REGCMD(TARGET_PC, 0x0014, 0),
        REGCMD(TARGET_PRE_ENABLE, 0, 0),
        REGCMD(TARGET_ENABLE, 0x0008, 0x18),
    };
    static_assert(regs.size() == RKNPU_I32_PROGRAM_WORDS);
    std::copy(regs.begin(), regs.end(), program);
    return 0;
}
