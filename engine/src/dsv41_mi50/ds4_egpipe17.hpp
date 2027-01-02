// Deferred Engram readiness for the single-sequence prefill pipeline.
#pragma once

#include "ds4_engram_io.hpp"
#include "ds4_prompt_gate.hpp"

namespace strata::ds4 {

// One producer per local table replaces the series of std::async tasks.
// admit(k) permits k+1, hence after recording the
// last DMA from slot (k-1)%2. No lock is held over HIP, I/O or a park.
struct EgPipeline17n {
    std::mutex mu;
    std::condition_variable cv;
    std::thread worker;
    int allowed = 0, done = -1, current = -1;
    bool stop = false, bad = false;
    const std::function<void()>* original = active_prompt_park;
    std::function<void()> on_park;
    int64_t ready[2]{}, entry = 0, hidden = 0, wait = 0, first = 0;
    int pending = 0;

    void start(int nk, std::atomic<bool>& failed, std::function<bool(int)> read) {
        // Keep the baseline guarantee for side decode: this chunk's
        // entries have reached the cache before yielding to the guest.
        if (original && *original) {
            on_park = [this] {
                if (current >= 0 && !collect()) return;
                (*original)();
            };
            active_prompt_park = &on_park;
        }
        worker = std::thread([this, nk, &failed, read] {
            for (int k = 0; k < nk; ++k) {
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return stop || k <= allowed; });
                    if (stop) return;
                }
                bool ok = false;
                try {
                    ok = !failed.load() && read(k);
                } catch (...) {
                    // A worker exception must wake the stage and signal
                    // peer cancellation before the thread exits.
                    ok = false;
                }
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if (!ok) {
                        // A failed DMA fence may affect later slot reuse, even
                        // during teardown. Never hide a device error on Stop.
                        failed.store(true);
                        bad = true;
                    } else {
                        ready[k % 2] = now_ns();
                        done = k;
                    }
                }
                cv.notify_all();
                if (!ok) return;
            }
        });
    }
    void admit(int k) {
        entry = now_ns();
        current = k;
        {
            std::lock_guard<std::mutex> lk(mu);
            allowed = k + 1;
        }
        cv.notify_all();
    }
    bool collect() {
        const int64_t start = now_ns();
        std::unique_lock<std::mutex> lk(mu);
        if (current < 0) return !bad;
        cv.wait(lk, [&] { return bad || done >= current; });
        if (bad) return false;
        const int64_t t = ready[current % 2], cost = now_ns() - start;
        if (t > entry) {
            ++pending;
            hidden += std::min(t, start) - entry;
        }
        if (!current) first = cost;
        wait += cost;
        current = -1;
        return true;
    }
    ~EgPipeline17n() {
        if (on_park) active_prompt_park = original;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        if (worker.joinable()) worker.join();
    }
};

}  // namespace strata::ds4
