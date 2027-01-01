// Cooperative pause of a fixed group of prefill workers. The engine is the
// sole controller. Every worker must depart exactly once, including on error.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>

namespace strata::ds4 {

class PromptGate {
public:
    explicit PromptGate(std::size_t workers) : active_(workers) {}

    // before_park, if any, runs on the calling worker outside the lock,
    // once per pause and before the worker counts as parked. pause() does
    // not return until it has finished on every worker still active.
    void poll(const std::function<void()>* before_park = nullptr) {
        if (!requested_.load(std::memory_order_acquire)) return;
        if (before_park && *before_park) (*before_park)();
        std::unique_lock<std::mutex> lock(mu_);
        if (!requested_.load(std::memory_order_relaxed)) return;
        ++parked_;
        if (parked_ == active_) ready_.notify_one();
        // A second pause can arrive before this worker wakes. It remains
        // counted until it actually leaves the gate under the same lock.
        released_.wait(lock, [&] { return !requested_.load(std::memory_order_relaxed); });
        --parked_;
    }

    void depart() {
        std::lock_guard<std::mutex> lock(mu_);
        --active_;
        if (parked_ == active_) ready_.notify_one();
    }

    bool pause() {
        std::unique_lock<std::mutex> lock(mu_);
        requested_.store(true, std::memory_order_release);
        ready_.wait(lock, [&] { return parked_ == active_; });
        if (active_) return true;
        requested_.store(false, std::memory_order_release);
        return false;
    }

    void resume() {
        std::lock_guard<std::mutex> lock(mu_);
        requested_.store(false, std::memory_order_release);
        released_.notify_all();
    }

private:
    std::atomic<bool> requested_{false};
    std::mutex mu_;
    std::condition_variable ready_, released_;
    std::size_t active_, parked_ = 0;
};

inline thread_local PromptGate* active_prompt_gate = nullptr;
// Optional per-worker hook for active_prompt_gate (see PromptGate::poll).
inline thread_local const std::function<void()>* active_prompt_park = nullptr;

inline void prompt_poll() {
    if (active_prompt_gate) active_prompt_gate->poll(active_prompt_park);
}

}  // namespace strata::ds4
