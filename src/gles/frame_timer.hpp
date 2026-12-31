#pragma once
#include "gles/gles_gl.hpp"
#include <atomic>
#include <chrono>
#include <cstdint>

namespace conduit::gles {
    // Where the time of a frame goes on the GL thread. Everything but fill() belongs to that thread.
    class frame_timer {
    public:
        using clock = std::chrono::steady_clock;

        void enable_gpu(const gl_api& gl) {
            if (!gl.glGenQueries || !gl.glDeleteQueries || !gl.glBeginQuery || !gl.glEndQuery ||
                !gl.glGetQueryObjectuiv || !gl.glGetQueryObjectui64v)
                return;
            gl.glGenQueries(1, &query_);
            if (query_)
                gl.glGetIntegerv(GL_GPU_DISJOINT_EXT, &disjoint_); // reading it clears what happened before
        }

        void release(const gl_api& gl) {
            if (!query_)
                return;
            if (state_ == state::timing)
                gl.glEndQuery(GL_TIME_ELAPSED_EXT);
            gl.glDeleteQueries(1, &query_);
            query_ = 0;
            state_ = state::idle;
        }

        // Around the replay of command lists.
        template <class F> void driver_work(F&& work) {
            const auto start = clock::now();
            work();
            add(driver_ns_, start);
        }

        // Around the swap, the end of one frame and the start of the next.
        template <class F> void swap(const gl_api& gl, F&& swap) {
            if (state_ == state::timing) {
                gl.glEndQuery(GL_TIME_ELAPSED_EXT);
                state_ = state::waiting;
            }
            const auto start = clock::now();
            swap();
            add(present_ns_, start);
            if (!query_)
                return;
            if (state_ == state::waiting)
                collect(gl);
            if (state_ == state::idle && ++frame_ % sampled_every == 0) {
                gl.glBeginQuery(GL_TIME_ELAPSED_EXT, query_);
                state_ = state::timing;
            }
        }

        void fill(auto& stats) const {
            stats.driver_thread_ns = driver_ns_.load(std::memory_order_relaxed);
            stats.present_ns = present_ns_.load(std::memory_order_relaxed);
            stats.gpu_time_ns = gpu_ns_.load(std::memory_order_relaxed);
            stats.gpu_time_frames = gpu_frames_.load(std::memory_order_relaxed);
        }

    private:
        enum class state { idle, timing, waiting };
        static constexpr uint32_t sampled_every = 16;

        static void add(std::atomic<uint64_t>& total, clock::time_point start) {
            const auto spent = std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - start).count();
            total.fetch_add(static_cast<uint64_t>(spent), std::memory_order_relaxed);
        }

        // Never waits: a result that is not there yet is asked for again at the next swap.
        void collect(const gl_api& gl) {
            GLuint ready = 0;
            gl.glGetQueryObjectuiv(query_, GL_QUERY_RESULT_AVAILABLE, &ready);
            if (!ready)
                return;
            state_ = state::idle;
            GLuint64 spent = 0;
            gl.glGetQueryObjectui64v(query_, GL_QUERY_RESULT, &spent);
            gl.glGetIntegerv(GL_GPU_DISJOINT_EXT, &disjoint_);
            constexpr uint64_t second = 1'000'000'000;
            if (disjoint_ || !spent || spent > second) // the clock of the card changed in between
                return;
            gpu_ns_.fetch_add(spent, std::memory_order_relaxed);
            gpu_frames_.fetch_add(1, std::memory_order_relaxed);
        }

        std::atomic<uint64_t> driver_ns_{0}, present_ns_{0}, gpu_ns_{0}, gpu_frames_{0};
        GLuint query_ = 0;
        GLint disjoint_ = 0;
        uint32_t frame_ = 0;
        state state_ = state::idle;
    };
}
