// Scalar parity and guard check for the paired AVX2 Q3_K projection.
// g++ -O3 -std=c++17 tools/mi50_cpu12_check.cpp -o /tmp/q3 && /tmp/q3
#include "../engine/src/dsv41_mi50/ds4_cpu12_q3.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace pair = strata::ds4::gguf::q3_pair;
using Bytes = std::vector<uint8_t>;

// Decode nibbles by scalar weight index. Follow the eight independent
// four-byte dot lanes and the ggml AVX2 FMA and horizontal reduction order.
static float scalar(const uint8_t* w, const uint8_t* a) {
    float sums[8] = {};
    for (int i = 0; i < pair::blocks; ++i, w += 110, a += 292) {
        float d;
        std::memcpy(&d, a, sizeof d);
        uint16_t bits;
        std::memcpy(&bits, w + 108, sizeof bits);
        const float mantissa = 1.f + (bits & 1023) / 1024.f;
        const float factor = std::ldexp(bits & 32768 ? -mantissa : mantissa, ((bits >> 10) & 31) - 15);
        int dot[8] = {};
        for (int j = 0; j < 256; ++j) {
            const int s = j / 16;
            const int scale = ((w[96 + s % 8] >> (4 * (s / 8))) & 15) +
                              (((w[104 + s % 4] >> (2 * (s / 4))) & 3) << 4) - 32;
            const int code = ((w[32 + 32 * (j / 128) + j % 32] >> (2 * ((j / 32) % 4))) & 3)
                             - ((w[j % 32] >> (j / 32)) & 1 ? 0 : 4);
            dot[(j / 4) % 8] += scale * code * static_cast<int8_t>(a[j + 4]);
        }
        for (int k = 0; k < 8; ++k)
            sums[k] = std::fma(factor * d, static_cast<float>(dot[k]), sums[k]);
    }
    for (int i = 4; i > 0; i /= 2)
        for (int j = 0; j < i; ++j)
            sums[j] += sums[j + i];
    return sums[0];
}

int main() {
    // The test requires an x86-64 AVX2/FMA/F16C host, like the kernel.
    std::mt19937 gen(1214);
    constexpr int n = 67, guard = 5, reps = 64;
    std::vector<uint8_t> w(n * pair::row_bytes + 2);
    std::array<Bytes, 2> a;
    std::array<std::array<float, n + 2 * guard>, 2> ref{}, result{};
    for (int pass = 0; pass < reps; ++pass) {
        auto* weights = w.data() + (pass & 1) * 2;
        for (auto& b : w) b = gen();
        for (int j = 0; j < n * pair::blocks; ++j) {
            uint8_t* b = weights + j * 110;
            if (pass < 4) {
                std::memset(b, pass & 1 ? 255 : 0, 96);
                std::memset(b + 96, pass & 2 ? 255 : 0, 12);
            }
            const uint16_t dw = (gen() & 0x83ff) | ((7 + gen() % 9) << 10);
            std::memcpy(b + 108, &dw, sizeof dw);
        }
        const int lo = pass % 8, hi = pass == 7 ? lo : n - pass % 5;
        for (int t = 0; t < 2; ++t) {
            a[t].resize(292 * pair::blocks);
            for (auto& b : a[t]) b = gen();
            for (int i = 0; i < pair::blocks; ++i) {
                const float f = pass == 4 ? 0.f : (static_cast<int>(gen() % 2001) - 1000) * 0.00013f;
                std::memcpy(&a[t][i * 292], &f, sizeof f);
                auto* q = &a[t][i * 292 + 4];
                if (pass < 4) std::memset(q, t ? 127 : 128, 256);
                q[(i * 41 + t * 13) % 256] = 128;
            }
            ref[t].fill(-987654.f);
            result[t] = ref[t];
            for (int r = lo; r < hi; ++r)
                ref[t][guard + r] = scalar(weights + r * pair::row_bytes, a[t].data());
        }
        const void* src[] = {a[0].data(), a[1].data()};
        float* dst[] = {result[0].data() + guard, result[1].data() + guard};
        pair::rows(weights, src, dst, lo, hi);
        for (int t = 0; t < 2; ++t) {
            if (std::memcmp(ref[t].data(), result[t].data(), ref[t].size() * sizeof(float))) {
                std::fprintf(stderr, "Q3_K pair mismatch in pass %d, token %d\n", pass, t);
                return 1;
            }
        }
    }
    std::printf("Q3_K pairs exact across %d passes including -128, both scale limits, empty and partial tiles, guards\n", reps);
}
