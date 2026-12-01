#pragma once
#include <condition_variable>
#include "common/inline_job.hpp"
#include <vector>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>

namespace conduit::gles {
    class gl_thread {
    public:
        gl_thread() = default;
        gl_thread(const gl_thread&) = delete;
        gl_thread& operator=(const gl_thread&) = delete;
        ~gl_thread() { stop(); }

        void start() {
#ifndef __EMSCRIPTEN__
            quit_ = false;
            thread_ = std::thread([this] { run(); });
            id_ = thread_.get_id();
#endif
        }

        void stop() {
#ifndef __EMSCRIPTEN__
            if (!thread_.joinable())
                return;
            {
                std::lock_guard lock(mutex_);
                quit_ = true;
            }
            cv_.notify_all();
            thread_.join();
#endif
        }

        bool on_thread() const {
#ifdef __EMSCRIPTEN__
            return true;
#else
            return std::this_thread::get_id() == id_;
#endif
        }

        // runs in order after everything posted before it
        template <class F> void post(F&& fn) {
#ifdef __EMSCRIPTEN__
            fn();
#else
            if (!thread_.joinable() || on_thread()) {
                fn();
                return;
            }
            bool wake;
            {
                std::lock_guard lock(mutex_);
                wake = queue_.empty();
                queue_.emplace_back(std::forward<F>(fn));
            }
            if (wake)
                cv_.notify_one();
#endif
        }

        // runs in order and waits for the result
        template <class F> auto call(F&& fn) -> std::invoke_result_t<F> {
#ifdef __EMSCRIPTEN__
            return fn();
#else
            using result = std::invoke_result_t<F>;
            if (!thread_.joinable() || on_thread())
                return fn();
            auto task = std::make_shared<std::packaged_task<result()>>(std::forward<F>(fn));
            std::future<result> future = task->get_future();
            post([task] { (*task)(); });
            return future.get();
#endif
        }

    private:
#ifndef __EMSCRIPTEN__
        void run() {
            std::vector<detail::inline_job> ready;
            for (;;) {
                {
                    std::unique_lock lock(mutex_);
                    cv_.wait(lock, [this] { return quit_ || !queue_.empty(); });
                    if (queue_.empty())
                        return;
                    ready.swap(queue_);
                }
                // Drain the ready batch outside the producer mutex. Newly posted
                // work follows this batch; on-thread recursive calls still run inline.
                for (auto& job : ready) {
                    job();
                    job.reset(); // release upload leases before the next job
                }
                ready.clear();
                // Avoid retaining a huge one-off producer burst forever.
                if (ready.capacity() > 16384)
                    std::vector<detail::inline_job>().swap(ready);
            }
        }

        std::thread thread_;
        std::thread::id id_;
        std::mutex mutex_;
        std::condition_variable cv_;
        std::vector<detail::inline_job> queue_;
        bool quit_ = false;
#endif
    };

}
