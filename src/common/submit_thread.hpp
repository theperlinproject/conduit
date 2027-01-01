#pragma once
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace conduit::detail {
    // Runs queue work in the order it was posted, away from the thread that records the frame.
    // Drivers spend a part of a millisecond in a submission and in a present; the recording thread gets it back.
    class submit_thread {
    public:
        submit_thread() = default;
        submit_thread(const submit_thread&) = delete;
        submit_thread& operator=(const submit_thread&) = delete;
        ~submit_thread() { stop(); }

        // Starting and stopping belong to the thread that submits.
        void start() {
            if (thread_.joinable())
                return;
            stopping_ = false;
            thread_ = std::thread([this] { run(); });
        }
        void stop() {
            if (!thread_.joinable())
                return;
            {
                std::lock_guard lock(mutex_);
                stopping_ = true;
            }
            wake_.notify_one();
            thread_.join();
        }
        bool running() const { return thread_.joinable(); }

        void post(std::function<void()> job) {
            {
                std::lock_guard lock(mutex_);
                jobs_.push_back(std::move(job));
            }
            wake_.notify_one();
        }

        // Returns when everything posted before the call has run.
        void flush() {
            if (!thread_.joinable() || std::this_thread::get_id() == thread_.get_id())
                return;
            std::unique_lock lock(mutex_);
            idle_.wait(lock, [this] { return jobs_.empty() && !busy_; });
        }

    private:
        void run() {
            std::unique_lock lock(mutex_);
            for (;;) {
                wake_.wait(lock, [this] { return stopping_ || !jobs_.empty(); });
                if (jobs_.empty())
                    return;
                std::function<void()> job = std::move(jobs_.front());
                jobs_.pop_front();
                busy_ = true;
                lock.unlock();
                job();
                job = nullptr;
                lock.lock();
                busy_ = false;
                if (jobs_.empty())
                    idle_.notify_all();
            }
        }

        std::mutex mutex_;
        std::condition_variable wake_, idle_;
        std::deque<std::function<void()>> jobs_;
        bool stopping_ = false, busy_ = false;
        std::thread thread_;
    };
}
