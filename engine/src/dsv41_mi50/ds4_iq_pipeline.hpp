// Single-node CPU expert execution for short DeepSeek decode windows.
#pragma once

#include "ds4_pool.hpp"

namespace strata::ds4 {

// Pool assigns tickets in order. When a down job starts, all producers
// have already claimed their tickets. A producer never waits for a reader.
// Jobs and counters use the entry's *schedule* index, even with lookahead.
template<class Gate, class Quant, class Down>
inline void iq_pipeline(Pool& pool, int ne, int gb, int db, Gate gate, Quant quant, Down down) {
    constexpr int max_entries = 16;
    struct alignas(64) State { std::atomic<int> left; };
    State state[max_entries];
    if (ne < 1 || ne > max_entries) std::abort();
    for (int i = 0; i < ne; ++i) state[i].left.store(gb + 1, std::memory_order_relaxed);
    pool.run(ne * (gb + db), [&](int j) {
        if (j < ne * gb) {
            gate(j);
            const int i = j / gb;
            auto& count = state[i].left;
            // Each release carries the completed tiles to the final producer.
            if (count.fetch_sub(1, std::memory_order_acq_rel) == 2) {
                quant(i);
                count.store(0, std::memory_order_release);
            }
        } else {
            const int idx = j - ne * gb;
            while (state[idx / db].left.load(std::memory_order_acquire)) cpu_relax();
            down(idx);
        }
    });
}

}  // namespace strata::ds4
