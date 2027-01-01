// Service resident requests on the decode lane while its CPU pool is
// working on a different stage. The requesting thread remains the only
// writer of the profile, the response ring and the retirement bitmap.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace strata::ds4::drain15 {

// Only the coordinator helps the pool with this scope installed. Workers
// from the same pool, and synchronous calls on other threads, see null.
class Scope {
    static inline thread_local Scope* current = nullptr;
    Scope* prior = current;
    void* arg;
    void (*invoke)(void*);
public:
    template<class F>
    Scope(bool enabled, F& fn) : arg(&fn), invoke([](void* p) { (*static_cast<F*>(p))(); }) {
        current = enabled ? this : nullptr;
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() { current = prior; }
    static void poll() {
        if (auto* p = current) p->invoke(p->arg);
    }
};

// The outer ring scan owns tail and its retirement. Do not steal its
// head (store cancellation), the request in flight or an abandoned slot.
// Validate all picks before recording any hit. No RAM lookup, cache
// eviction, profile writeback or CPU work can run recursively here.
template<size_t Ring, class Requests, class Layers, class Eligible, class Publish>
inline void poll_resident(unsigned tail, unsigned scan, unsigned busy, uint8_t (&done)[Ring],
                          const std::atomic<int> (&layer_of)[Ring], const Requests& reqs, const Layers& layers,
                          uint32_t* profile, int stride, Eligible eligible, Publish publish) {
    for (unsigned off = 1; off < scan; ++off) {
        const unsigned s = tail + off;
        const unsigned slot = s % Ring;
        if (!s || s == busy || done[slot]) continue;
        const auto& r = reqs[slot];
        if (*(const volatile unsigned*) &r.seq != s) continue;
        std::atomic_thread_fence(std::memory_order_acquire);
        const int li = layer_of[slot].load(std::memory_order_acquire);
        if (li < 0 || (size_t) li >= layers.size()) continue;
        const auto& l = layers[(size_t) li];
        const int T = r.T;
        if (T < 1 || T > 2 || l.k_exp != 5 || l.n_exp != stride || l.mtp || l.cpu_only || l.rc_n ||
            l.slot.size() < (size_t) stride || !eligible(li, s)) continue;
        bool resident = true;
        for (int t = 0; t < T && resident; ++t)
            for (int k = 0; k < 5; ++k) {
                const int e = r.ids[t][k];
                if ((unsigned) e >= (unsigned) stride || l.slot[(size_t) e] < 0) {
                    resident = false;
                    break;
                }
            }
        if (!resident) continue;
        auto* hits = profile + (size_t) li * stride;
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < 5; ++k) ++hits[r.ids[t][k]];
        publish(slot, s, T);
    }
}

}  // namespace strata::ds4::drain15
