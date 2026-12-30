// Standalone: c++ -std=c++17 -O2 -pthread -I engine/src/dsv41_mi50 this_file.cpp
// Run with DS4_POOL_BATCH_DONE=0 and =1 to exercise both publication strategies.
#include "ds4_pool.hpp"

#include <array>
#include <cstdio>

int main() {
    constexpr int limit = 257;
    for (int spin : {0, 200}) {
        for (int workers : {0, 1, 7, 15}) {
            strata::ds4::Pool pool(workers, {}, spin);
            std::array<std::atomic<int>, limit> seen{};
            std::array<int, limit> written{};
            for (auto& s : seen) s.store(0);
            for (int g = 1; g <= 2048; ++g) {
                const int n = (g * 23) % (limit + 1);
                const std::function<void(int)> f = [&](int i) {
                    if (i < 0 || i >= n || seen[i].fetch_add(1, std::memory_order_relaxed)) std::abort();
                    if ((i + g) % 97 == 0) std::this_thread::yield();
                    written[i] = g;
                };
                if (g % 3 == 0) {
                    pool.run(n, f);
                } else {
                    pool.start(n, f);
                    if (!workers || g % 3 == 1) pool.help();
                    pool.wait();
                }
                for (int i = 0; i < n; ++i) {
                    if (written[i] != g || seen[i].exchange(0, std::memory_order_relaxed) != 1) return 1;
                }
                if (g % 211 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
    }
    std::puts("PASS: 16384 batches (run, start/help/wait, start/wait, spin and sleep)");
}
