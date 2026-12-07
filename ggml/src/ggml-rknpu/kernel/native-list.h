#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <new>

template <typename T, size_t Capacity>
class rknpu_native_list {
    std::array<T, Capacity> local;
    std::unique_ptr<T[]> heap;
    T * list;

public:
    explicit rknpu_native_list(size_t count) : heap(count > Capacity ? new (std::nothrow) T[count] : nullptr),
            list(count > Capacity ? heap.get() : local.data()) {}

    T * data() { return list; }
    T & operator[](size_t index) { return list[index]; }
};
