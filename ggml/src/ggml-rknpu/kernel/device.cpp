#include "rknpu_api.h"
#include "native-list.h"

#include <npu_hw.h>
#include <rocket_npu.h>
extern "C" {
#include <rocket_chain.h>
void rocket_pin_worker_based(int index, int base);
int rknpu_submit_three_supported(void) __attribute__((weak));
int rknpu_submit_three(int fd, const rocket_task_desc tasks[3]) __attribute__((weak));
}

#include <cerrno>

static_assert(RKNPU_DMA_PADDING == RK3588_CBUF_BANK_BYTES);

namespace {

rocket_bo native_buffer(const rknpu_buffer_object & buffer) {
    return { buffer.handle, buffer.dma_address, buffer.private_mapping_offset, buffer.size, buffer.ptr, buffer.private_object };
}

void update_buffer(rknpu_buffer_object & buffer, const rocket_bo & native) {
    buffer = { native.handle, native.dma_address, native.size, native.ptr, native.mmap_offset, native.obj_addr };
}

template <typename Sync>
int sync_ranges(const rknpu_buffer_object & buffer, const rknpu_buffer_range * ranges, unsigned count, Sync sync) {
    auto native = native_buffer(buffer);
    rknpu_native_list<rocket_bo_range, 4> list(count);
    if (!list.data()) return -ENOMEM;
    for (unsigned i = 0; i < count; ++i) {
        list[i] = { ranges[i].offset, ranges[i].size };
    }
    return sync(&native, list.data());
}

template <typename Submit>
int with_tasks(const rknpu_task * tasks, uint32_t count, Submit submit) {
    rknpu_native_list<rocket_task_desc, 64> list(count);
    if (!list.data()) return -ENOMEM;
    for (uint32_t i = 0; i < count; ++i) {
        list[i] = { tasks[i].regcmd, tasks[i].regcmd_count };
    }
    return submit(list.data());
}

} // namespace

int rknpu_device_open(void) {
    return rocket_open();
}

void rknpu_device_close(int fd) {
    rocket_close(fd);
}

void rknpu_pin_worker(int index, int base) {
    rocket_pin_worker_based(index, base);
}

int rknpu_buffer_alloc(int fd, size_t size, rknpu_buffer_object * buffer) {
    auto native = native_buffer(*buffer);
    const int status = rocket_bo_alloc32(fd, size, &native);
    update_buffer(*buffer, native);
    return status;
}

int rknpu_buffer_ensure(int fd, rknpu_buffer_object * buffer, size_t size) {
    auto native = native_buffer(*buffer);
    const int status = rocket_bo_ensure32(fd, &native, size);
    update_buffer(*buffer, native);
    return status;
}

void rknpu_buffer_free(int fd, rknpu_buffer_object * buffer) {
    auto native = native_buffer(*buffer);
    rocket_bo_free(fd, &native);
    update_buffer(*buffer, native);
}

int rknpu_buffer_begin_cpu(int fd, rknpu_buffer_object * buffer, int write, uint64_t timeout_ns) {
    auto native = native_buffer(*buffer);
    return rocket_bo_prep(fd, &native, write, timeout_ns);
}

int rknpu_buffer_end_cpu(int fd, rknpu_buffer_object * buffer) {
    auto native = native_buffer(*buffer);
    return rocket_bo_fini(fd, &native);
}

int rknpu_buffer_begin_cpu_ranges(int fd, rknpu_buffer_object * buffer, const rknpu_buffer_range * ranges,
        unsigned count, uint64_t timeout_ns) {
    return sync_ranges(*buffer, ranges, count, [&](rocket_bo * native, const rocket_bo_range * list) {
        return rocket_bo_prep_ranges(fd, native, list, count, timeout_ns);
    });
}

int rknpu_buffer_end_cpu_ranges(int fd, rknpu_buffer_object * buffer, const rknpu_buffer_range * ranges, unsigned count) {
    return sync_ranges(*buffer, ranges, count, [&](rocket_bo * native, const rocket_bo_range * list) {
        return rocket_bo_fini_ranges(fd, native, list, count);
    });
}

bool rknpu_chain_enabled(void) {
    return rkt_chain_enabled();
}

size_t rknpu_chain_words(uint32_t words) {
    return rkt_chain_words(words);
}

static bool command_slot_fits(const rknpu_buffer_object & commands, size_t offset, uint32_t words) {
    const size_t capacity = commands.size / sizeof(uint64_t);
    return commands.ptr && words && offset <= capacity && words <= capacity - offset;
}

int rknpu_chain_pack(bool chained, rknpu_buffer_object * commands, rknpu_task * task,
        size_t index, bool last, const uint64_t * program, uint32_t words, size_t stride) {
    if (!commands || !task || !program) return -EINVAL;
    if (chained) stride = rkt_chain_words(words);
    if (index && (!stride || stride < words || index > commands->size / sizeof(uint64_t) / stride)) return -EINVAL;
    const size_t offset = index * stride;
    if (chained) {
        if (!last && stride > commands->size / sizeof(uint64_t) - offset) return -EINVAL;
        return rknpu_chain_pack_at(commands, task, offset, last ? offset : offset + stride, program, words, words);
    }
    if (!command_slot_fits(*commands, offset, words)) return -EINVAL;
    auto native = native_buffer(*commands);
    const size_t bytes = offset * sizeof(uint64_t);
    native.ptr = static_cast<char *>(native.ptr) + bytes;
    native.dma_address += bytes;
    native.size -= bytes;
    rocket_task_desc native_task;
    const int status = rkt_chain_pack(false, &native, &native_task, 0, program, words, stride);
    if (!status) *task = { native_task.regcmd, native_task.regcmd_count };
    return status;
}

int rknpu_chain_pack_at(rknpu_buffer_object * commands, rknpu_task * task,
        size_t offset, size_t next_offset, const uint64_t * program, uint32_t words, uint32_t next_words) {
    if (!commands || !task || !program || !command_slot_fits(*commands, offset, words)) return -EINVAL;
    if (next_offset != offset && (!command_slot_fits(*commands, next_offset, next_words) ||
            (next_offset > offset ? next_offset - offset < words : offset - next_offset < next_words))) return -EINVAL;
    auto native = native_buffer(*commands);
    rocket_task_desc native_task;
    const int status = rkt_chain_pack_at(&native, &native_task, 0, offset, next_offset, program, words, next_words);
    if (!status) *task = { native_task.regcmd, native_task.regcmd_count };
    return status;
}

int rknpu_chain_verify(const rknpu_buffer_object * commands, const rknpu_task * tasks, int count) {
    if (!commands || !commands->ptr || count < 0 || (count && !tasks)) return -EINVAL;
    const auto native = native_buffer(*commands);
    return with_tasks(tasks, count, [&](const rocket_task_desc * list) {
        return rkt_chain_verify(&native, list, count);
    });
}

int rknpu_submit_program(int fd, const rknpu_buffer_object * commands, uint32_t words,
        const uint32_t * inputs, uint32_t input_count, const uint32_t * outputs, uint32_t output_count, uint32_t timeout_ms) {
    if (!commands || !command_slot_fits(*commands, 0, words)) return -EINVAL;
    const auto native = native_buffer(*commands);
    return rocket_submit_matmul(fd, &native, words, inputs, input_count, outputs, output_count, timeout_ms);
}

int rknpu_submit_tasks(int fd, const rknpu_task * tasks, uint32_t count,
        const uint32_t * inputs, uint32_t input_count, const uint32_t * outputs, uint32_t output_count, uint32_t flags) {
    if ((count && !tasks) || (flags & ~(RKNPU_SUBMIT_CHAINED | RKNPU_SUBMIT_POOL_DONE))) return -EINVAL;
    uint32_t native_flags = flags & RKNPU_SUBMIT_CHAINED ? ROCKET_JOB_BATCHED : 0;
    if ((flags & RKNPU_SUBMIT_POOL_DONE) && rocket_ppu_done_supported()) native_flags |= ROCKET_JOB_PPU_DONE;
    return with_tasks(tasks, count, [&](const rocket_task_desc * list) {
        return rocket_submit_tasks_flags(fd, list, count, inputs, input_count, outputs, output_count, native_flags);
    });
}

bool rknpu_submit_parallel_supported(void) {
    return rknpu_submit_three && rknpu_submit_three_supported && rknpu_submit_three_supported();
}

int rknpu_submit_parallel(int fd, const rknpu_task * tasks, uint32_t count) {
    if (!tasks || count != 3) return -EINVAL;
    if (!rknpu_submit_parallel_supported()) return -ENOTSUP;
    return with_tasks(tasks, count, [&](const rocket_task_desc * list) {
        return rknpu_submit_three(fd, list);
    });
}

extern "C" int rknpu_submit_four_attention(int fd, const rocket_task_desc tasks[4]) __attribute__((weak));

int rknpu_submit_attention_chain(int fd, const rknpu_task * tasks);
int rknpu_submit_attention_chain(int fd, const rknpu_task * tasks) {
    if (!rknpu_submit_four_attention || !rknpu_submit_parallel_supported()) return -ENOTSUP;
    return with_tasks(tasks, 4, [&](const rocket_task_desc * list) { return rknpu_submit_four_attention(fd, list); });
}
