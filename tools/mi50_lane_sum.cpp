// Compare the optional MI50 host reduction with serve_lane's original
// loop. Synthetic ordinary RAM only, without PCIe, GPU or model execution.
// Build: c++ -std=c++17 -O3 tools/mi50_lane_sum.cpp -o /tmp/lane
// Run: /tmp/lane && DS4_MI50_LANE_SUM=1 /tmp/lane --bench
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#define STRATA_USE_HIP 1
#define STRATA_EXPERIMENTAL_GFX906 1
#include "../engine/src/dsv41_mi50/ds4_lane_sum.hpp"

namespace {
constexpr int TMax = 16, picks = 8, D = 5120, slots = TMax * picks;
struct Response {
    unsigned seq;
    int pad[3], cpu[TMax];
    float part[TMax][8192];
};

struct Inputs {
    int token[slots];
    float weight[slots];
    std::vector<float> y = std::vector<float>(slots * D);
};

void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

using Sum = bool (*)(Response&, int, int, int, const Inputs&);
__attribute__((noinline)) bool original(Response& out, int T, int width, int n, const Inputs& in) {
    for (int t = 0; t < T; ++t) {
        bool any = false;
        for (int sl = 0; sl < n; ++sl) any = any || in.token[sl] == t;
        if (!any) continue;
        float* o = out.part[t];
        for (int i = 0; i < width; ++i) o[i] = 0.0f;
        for (int sl = 0; sl < n; ++sl) {
            if (in.token[sl] != t) continue;
            const float* y = in.y.data() + (size_t) sl * width;
            for (int i = 0; i < width; ++i) o[i] += in.weight[sl] * y[i];
        }
        out.cpu[t] = 1;
    }
    return true;
}
__attribute__((noinline)) bool candidate(Response& out, int T, int width, int n, const Inputs& in) {
    return strata::ds4::lane_sum::try_apply(out, T, width, n, in.token, in.weight, in.y.data());
}

void test(Inputs& in, bool enabled) {
    auto ref = std::make_unique<Response>(), got = std::make_unique<Response>();
    std::memset(ref.get(), 0x5a, sizeof(Response));
    std::fill_n(ref->cpu, TMax, 0);
    *got = *ref;
    auto fallback = [&](int t, int width, int n) {
        require(!candidate(*got, t, width, n, in), "expected fallback");
        require(!std::memcmp(ref.get(), got.get(), sizeof(Response)), "fallback modified response");
    };
    in.token[0] = 0;
    in.weight[0] = 1;
    if (!enabled) {
        fallback(1, D, 1);
        std::puts("fallback verified");
        return;
    }
    fallback(1, 4096, 1);
    fallback(1, D + 1, 1);
    fallback(0, D, 1);
    fallback(TMax + 1, D, 1);
    fallback(1, D, 0);
    fallback(TMax, D, slots + 1);
    in.token[0] = -1;
    fallback(2, D, 1);
    in.token[0] = 2;
    fallback(2, D, 1);
    std::fill_n(in.token, 10, 0);
    in.token[0] = 1;
    fallback(2, D, 10);
    auto compare = [&](int t, int n) {
        // Leave all unused tokens, slot padding and the sequence word
        // poisoned to detect changes outside the published response.
        std::memset(ref.get(), 0x5a, sizeof(Response));
        std::fill_n(ref->cpu, TMax, 0);
        *got = *ref;
        original(*ref, t, D, n, in);
        require(candidate(*got, t, D, n, in), "unexpected fallback");
        require(!std::memcmp(ref.get(), got.get(), sizeof(Response)), "lane reduction differs");
    };
    // A product can produce -0, while +0 + (-0) must be +0.
    in.token[0] = 0;
    in.weight[0] = -1.0f;
    std::fill_n(in.y.data(), D, 0.0f);
    compare(1, 1);
    require(!std::signbit(got->part[0][0]), "negative output zero");
    // A fused multiply-add can differ from multiply followed by add.
    // Compare using the current compiler's contraction mode.
    in.token[1] = 0;
    in.weight[1] = 1.0f + 0x1p-23f;
    std::fill_n(in.y.data(), D, 1.0f);
    std::fill_n(in.y.data() + D, D, 1.0f - 0x1p-23f);
    compare(1, 2);
    std::printf("contraction witness %a\n", (double) got->part[0][0]);

    std::mt19937 rng(1214);
    std::uniform_real_distribution<float> weights(-1.0f, 1.0f), outputs(-7.0f, 7.0f);
    for (auto& f : in.y) f = outputs(rng);
    for (int t = 1; t <= TMax; ++t) {
        for (int r = 0; r < 24; ++r) {
            int n = 0;
            for (int i = 0; i < t; ++i) {
                const int m = r < picks ? r + 1 : (int) (rng() % (picks + 1));
                for (int j = 0; j < m; ++j) {
                    in.token[n] = i;
                    in.weight[n++] = weights(rng);
                }
            }
            if (!n) { in.token[0] = t - 1; in.weight[0] = -0.f; n = 1; }
            std::shuffle(in.token, in.token + n, rng);
            compare(t, n);
        }
    }
    std::puts("exact 384 mixed windows, signed zero, contraction and fallback");
}

void bench(Inputs& in) {
    auto ring = std::make_unique<Response[]>(16);
    std::mt19937 rng(906);
    std::puts("tokens picks iterations original_ns candidate_ns delta");
    for (int t : {1, 2, 8, 16}) {
        for (int p = 1; p <= picks; ++p) {
            const int n = t * p;
            for (int i = 0; i < n; ++i) {
                in.token[i] = i % t;
                in.weight[i] = .125f * (1 + (i % 5));
            }
            std::shuffle(in.token, in.token + n, rng);
            const int reps = 4096 / n;
            auto timing = [&](Sum sum) {
                const auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < reps; ++i) {
                    Response& out = ring[i % 16];
                    require(sum(out, t, D, n, in), "benchmark fallback");
                    asm volatile("" : : "r"(&out) : "memory");
                }
                return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() / reps;
            };
            std::vector<double> a, b;
            for (int r = -1; r < 9; ++r) {
                const double x = timing(r & 1 ? original : candidate);
                const double y = timing(r & 1 ? candidate : original);
                if (r >= 0) { a.push_back(r & 1 ? x : y); b.push_back(r & 1 ? y : x); }
            }
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            std::printf("%2d %d %4d %10.1f %10.1f %+.2f%%\n", t, p, reps, a[4], b[4], (b[4] / a[4] - 1) * 100);
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    const char* v = std::getenv("DS4_MI50_LANE_SUM");
    bool enabled = v && !std::strcmp(v, "1");
#if defined(__x86_64__) && !defined(__FAST_MATH__)
    enabled = enabled && __builtin_cpu_supports("avx2");
#else
    enabled = false;
#endif
    Inputs in;
    test(in, enabled);
    if (argc > 1) {
        require(argc == 2 && !std::strcmp(argv[1], "--bench") && enabled, "benchmark requires enabled AVX2");
        bench(in);
    }
}
