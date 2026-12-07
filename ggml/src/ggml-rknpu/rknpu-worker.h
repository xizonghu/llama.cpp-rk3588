#pragma once

#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

class rknpu_cpu_worker {
    std::mutex mutex;
    std::condition_variable ready, done;
    bool stopping = false;
    std::function<void()> work;
    std::thread thread;

public:
    explicit rknpu_cpu_worker(std::function<void()> init) : thread([this, init = std::move(init)] {
        init();
        std::unique_lock<std::mutex> lock(mutex);
        while (!stopping) {
            ready.wait(lock, [&] { return stopping || bool(work); });
            if (stopping) break;
            lock.unlock();
            work();
            lock.lock();
            work = {};
            done.notify_one();
        }
    }) {}

    ~rknpu_cpu_worker() {
        wait();
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        ready.notify_one();
        thread.join();
    }

    void submit(std::function<void()> job) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            work = std::move(job);
        }
        ready.notify_one();
    }

    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        done.wait(lock, [&] { return !work; });
    }
};
