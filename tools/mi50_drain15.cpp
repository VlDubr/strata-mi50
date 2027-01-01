// Isolate host response latency while the CPU computes a routed expert.
// The waiting stages are already ready when the busy request starts.
// This measures the opportunity to overlap work, without a GPU or a model.
/*
g++ -std=c++17 -O3 -mavx2 -mfma -mf16c -ffunction-sections -fdata-sections -Iengine/include \
    -Iengine/third_party/ggml -pthread tools/mi50_drain15.cpp engine/src/kernels/cpu/iq_avx2.cpp \
    -Wl,--gc-sections -o /tmp/drain15
DS4_POOL_BATCH_DONE=1 taskset -c 0-15 /tmp/drain15 16 31
*/
#include "../engine/src/dsv41_mi50/ds4_drain15.hpp"
#include "../engine/src/dsv41_mi50/ds4_pool.hpp"
#include "../engine/src/dsv41_mi50/ds4_q3_zen2.hpp"
#include "../engine/src/dsv41_mi50/ds4_xxs_zen2.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"

#include <algorithm>
#include <array>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cmath>
#include <cstdio>

namespace xxs = strata::ds4::gguf::xxs_zen2;
namespace q3 = strata::ds4::gguf::q3_zen2;
using namespace strata::ds4;
using Clock = std::chrono::steady_clock;
using strata::kernels::cpu::q8k_quant_avx2;
constexpr int N = 256, E = 5120, FF = 2304;
struct Request {
    unsigned seq = 0;
    int T = 1;
    int ids[2][5] = {{0, 1, 2, 3, 4}, {8, 1, 7, 3, 9}};
    uint8_t unused[4096] = {};
};
struct Layer {
    int k_exp = 5, n_exp = N, rc_n = 0;
    bool mtp = false, cpu_only = false;
    std::vector<int> slot = std::vector<int>(N, 0);
};
struct Ring {
    uint8_t done[N] = {};
    std::atomic<int> layer_of[N];
    std::vector<Request> reqs{N};
    std::vector<Layer> layers{40};
    std::array<uint32_t, 40 * N> hits{};
    const std::thread::id owner = std::this_thread::get_id();
    unsigned tail = 0, busy = 0, scan = 0;
    int count = 0;
    Ring() {
        for (auto& i : layer_of) i.store(0);
        for (auto& l : layers) l.slot[17] = -1;
    }
    Request& ready(unsigned off, int li) {
        const unsigned s = tail + off, i = s % N;
        layer_of[i].store(li);
        reqs[i] = Request{};
        reqs[i].seq = s;
        return reqs[i];
    }
    void poll() {
        assert(owner == std::this_thread::get_id());
        drain15::poll_resident(tail, scan, busy, done, layer_of, reqs, layers, hits.data(), N,
            [](int li, unsigned) { return li != 13; },
            [&](unsigned i, unsigned s, int t) {
                assert(s && s != busy && i == s % N && !done[i] && t == reqs[i].T);
                done[i] = 1;
                ++count;
            });
    }
};

static void check_guards() {
    for (unsigned tail : {1u, 243u, 0xffffffedu}) {
        Ring r;
        r.busy = tail + 2;
        r.tail = tail;
        r.scan = 40;
        for (int i = 0; i <= 21; ++i) r.ready(i, i);
        r.done[(tail + 1) % N] = 1;
        r.ready(3, -2);
        r.ready(4, 40);
        r.ready(5, 5).T = 3;
        r.ready(6, 6).ids[0][4] = -1;
        r.ready(7, 7).ids[0][4] = N;
        r.ready(8, 8).ids[0][4] = 17;
        r.layers[9].rc_n = 1;
        r.layers[10].mtp = true;
        r.layers[11].cpu_only = true;
        r.layers[12].slot.clear();
        r.layers[14].n_exp = 15;
        r.layers[15].k_exp = 6;
        r.ready(16, 16).seq -= N;
        auto& miss = r.ready(17, 17);
        miss.T = 2;
        miss.ids[1][4] = 17;
        r.ready(18, 18).T = 0;
        r.ready(20, 20).T = 2;
        r.ready(40, 22);
        r.poll();
        r.poll();
        std::array<uint32_t, 40 * N> expected{};
        int published = 0;
        for (int i : {19, 20, 21}) {
            if (!(tail + i)) continue;
            const auto& req = r.reqs[(tail + i) % N];
            for (int t = 0; t < req.T; ++t) for (int e : req.ids[t]) ++expected[i * N + e];
            ++published;
        }
        assert(r.count == published && r.hits == expected);
        // A newly published slot can become ready on a later tile.
        // Leaving the scope must also erase the coordinator's callback.
        auto progress = [&] { r.poll(); };
        {
            drain15::Scope hook(true, progress);
            r.ready(25, 25);
            drain15::Scope::poll();
            drain15::Scope::poll();
            assert(r.count == published + 1);
        }
        r.ready(26, 26);
        drain15::Scope::poll();
        assert(r.count == published + 1);
    }
}

int main(int argc, char** argv) {
    const int threads = argc > 1 ? std::atoi(argv[1]) : 16;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 13;
    if (threads < 1 || threads > 32 || reps < 1 || reps > 99) return 2;
    check_guards();
    Pool pool(threads - 1, {}, 20000);
    constexpr int groups = 9;
    constexpr size_t gu = FF * xxs::row_bytes, dn = E * q3::row_bytes;
    std::vector<uint8_t> weights(groups * (2 * gu + dn));
    std::vector<float> x(E), h(FF), y(E * groups), ref(y.size());
    std::vector<uint8_t> xq(20 * 292), hq(9 * 292);
    unsigned st = 1214;
    auto next = [&] { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return st; };
    for (auto& b : weights) b = (uint8_t) next();
    for (int i = 0; i < groups; ++i) {
        auto* p = weights.data() + i * (2 * gu + dn);
        for (size_t j = 0; j < 2 * gu; j += 66) p[j + 1] = 0x18;
        for (size_t j = 0; j < dn; j += 110) p[2 * gu + j + 109] = 0x18;
    }
    for (auto& v : x) v = ((int) (next() % 203) - 101) / 128.f;
    q8k_quant_avx2(x.data(), xq.data(), E);
    for (int waiting : {0, 3}) {
        Ring ring;
        ring.tail = ring.busy = 252;
        ring.scan = waiting ? 160 : 40;
        ring.ready(0, 0).ids[0][4] = 17;
        for (int j = 1; j <= waiting; ++j) ring.ready(j * 40, j).T = 1 + (j & 1);
        std::vector<double> elapsed[2], delay[2];
        for (int rep = 0; rep <= reps; ++rep) for (int k = 0; k < 2; ++k) {
            const int enabled = rep % 2 ^ k;
            std::fill(y.begin(), y.end(), -1234.0f);
            for (int i = 0; i < groups; ++i) {
                auto* p = weights.data() + i * (2 * gu + dn);
                std::memset(ring.done, 0, N);
                ring.count = 0;
                ring.hits.fill(0);
                const auto t0 = Clock::now();
                double us = 0;
                auto progress = [&] {
                    ring.poll();
                    if (waiting && !us && ring.count == waiting)
                        us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
                };
                {
                    drain15::Scope hook(enabled, progress);
                    pool.run(FF / 48, [&](int j) {
                        float a[48], b[48];
                        auto* tile = p + j * 48 * xxs::row_bytes;
                        xxs::selected(tile, xq.data(), a, 0, 48);
                        xxs::selected(tile + gu, xq.data(), b, 0, 48);
                        for (int k = 0; k < 48; ++k) h[48 * j + k] = a[k] / (1 + std::exp(-a[k])) * b[k];
                        drain15::Scope::poll();
                    });
                    q8k_quant_avx2(h.data(), hq.data(), FF);
                    pool.run(E / 64, [&](int j) {
                        q3::rows(p + 2 * gu, hq.data(), y.data() + i * E, 64 * j, 64 * j + 64);
                        drain15::Scope::poll();
                    });
                }
                progress();
                const double cpu = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
                assert(ring.count == waiting);
                for (int j = 1; j <= waiting; ++j) {
                    const auto& req = ring.reqs[(ring.tail + j * 40) % N];
                    for (int t = 0; t < req.T; ++t)
                        for (int e : req.ids[t]) assert(ring.hits[j * N + e]-- > 0);
                }
                for (auto v : ring.hits) assert(v == 0);
                if (rep) {
                    elapsed[enabled].push_back(cpu);
                    delay[enabled].push_back(us);
                }
            }
            if (!rep && !k) ref = y;
            if (std::memcmp(ref.data(), y.data(), y.size() * sizeof(float))) return 1;
        }
        auto median = [](std::vector<double>& v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        std::printf("threads=%d ready=%d n=%d cpu_us=%.3f->%.3f reply_us=%.3f->%.3f profile+rows exact\n",
                    threads, waiting, groups * reps, median(elapsed[0]), median(elapsed[1]), median(delay[0]), median(delay[1]));
    }
    return 0;
}
