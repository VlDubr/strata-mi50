// Standalone AVX2 comparison with the production IQ2_XXS multi-token dispatcher.
/*
g++ -std=c++17 -O3 -mavx2 -mfma -mf16c -ffunction-sections -fdata-sections -Iengine/include \
    -pthread tools/mi50_cpu11.cpp engine/src/quant/x86/dot_avx2.cpp -Wl,--gc-sections -o /tmp/cpu11
DS4_POOL_BATCH_DONE=1 /tmp/cpu11 16 32 9
DS4_POOL_BATCH_DONE=1 /tmp/cpu11 16 32 9 2
Arguments: threads, number of 2304-row matrices, repeats (zero checks only), tokens per expert.
*/
#include "../engine/src/dsv41_mi50/ds4_xxs_zen2.hpp"
#include "../engine/src/dsv41_mi50/ds4_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace strata::quant::avx2 {
void dot_iq2_xxs_q8_K_mt_avx2(int n, const void* w_base, size_t row_bytes, const void* const* acts,
                              int nt, float* const* out, int r0, int r1, float scale);
}

namespace xxs = strata::ds4::gguf::xxs_zen2;
using Fn = void (*)(const uint8_t*, const void* const*, float* const*, int, int);
template<int nt>
static void reference(const uint8_t* src, const void* const* act, float* const* out, int r0, int r1) {
    strata::quant::avx2::dot_iq2_xxs_q8_K_mt_avx2(5120, src, xxs::row_bytes, act, nt, out, r0, r1, 1.0f);
}
template<int mode, int pf = 0>
static void single(const uint8_t* src, const void* const* act, float* const* out, int r0, int r1) {
    xxs::rows<mode,pf>(src, act[0], out[0], r0, r1);
}

int main(int argc, char** argv) {
    const int threads = argc > 1 ? std::atoi(argv[1]) : 1;
    const int matrices = argc > 2 ? std::atoi(argv[2]) : 4;
    const int repeats = argc > 3 ? std::atoi(argv[3]) : 7;
    const int nt = argc > 4 ? std::atoi(argv[4]) : 1;
    if (threads < 1 || threads > 128 || matrices < 1 || matrices > 512 || repeats < 0 || repeats > 99 ||
        (nt != 1 && nt != 2)) return 2;
    constexpr int tile = 48;
    const int n = 2304 * matrices;
    std::vector<uint8_t> w(n * xxs::row_bytes);
    constexpr int stride = 292 * xxs::blocks;
    std::vector<uint8_t> a(nt * stride);
    const void* acts[] = {a.data(), a.data() + stride};
    std::vector<float> expected(nt*(n+1), 11.f), actual(nt*(n+1), 11.f);
    float* ref[] = {expected.data(), expected.data() + n+1};
    float* got[] = {actual.data(), actual.data() + n+1};
    unsigned st = 37;
    auto random = [&] { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return st; };
    for (auto& b : w) b = (uint8_t)random();
    for (size_t j=0; j<w.size(); j+=66) {
        uint16_t scale = (uint16_t)(0x1000 + random()%0x1800);
        std::memcpy(&w[j], &scale, sizeof scale);
    }
    for (auto& b : a) b = (uint8_t)random();
    for (size_t j=0; j<a.size(); j+=292) {
        float scale = (float)((int)(random()%2001)-1000) * 0.00005f;
        std::memcpy(&a[j], &scale, sizeof scale);
        a[j+4] = 128; // -128 activation wrap
    }
    struct Trial { const char* name; Fn run; std::vector<double> time{}; };
    std::vector<Trial> cases = {
        {"reference", reference<1>}, {"scalar", single<0>}, {"gather", single<1>}, {"mixed", single<2>},
        {"set", single<3>}, {"scalar-pf", single<0,6>}, {"gather-pf", single<1,6>},
        {"mixed-pf", single<2,6>}, {"set-pf", single<3,6>}
    };
    if (nt == 2) cases = {{"reference", reference<2>}, {"pair", xxs::selected_pair}};
    strata::ds4::Pool pool(threads-1, {}, 2000);
    auto run = [&](Fn fn, float* const* dst) {
        pool.run(n/tile, [&](int i) {
            fn(w.data(), acts, dst, tile*i, tile*(i+1));
        });
    };
    cases[0].run(w.data(),acts,ref,3,52);
    for (auto& c: cases) {
        c.run(w.data(),acts,got,3,52);
        if (std::memcmp(expected.data(),actual.data(),expected.size()*sizeof(float))) {
            std::fprintf(stderr,"row bounds or mismatch: %s\n", c.name);
            return 1;
        }
        std::fill(actual.begin(),actual.end(),11.f);
    }
    run(cases[0].run,ref);
    for (auto& c: cases) {
        run(c.run,got);
        if (std::memcmp(expected.data(),actual.data(),expected.size()*sizeof(float))) {
            std::fprintf(stderr,"parallel mismatch: %s\n",c.name);
            return 1;
        }
        std::fill(actual.begin(),actual.end(),11.f);
    }
    std::printf("%d threads, %d rows exact, %d repeats, %.1f MB, nt=%d\n", threads,n,repeats,w.size()/1e6,nt);
    if (repeats == 0) return 0;
    for (int rep=0;rep<repeats;++rep) {
        for (size_t i=0;i<cases.size();++i) {
            auto& c=cases[rep%2 ? cases.size()-1-i : i];
            const auto t0=std::chrono::steady_clock::now();
            run(c.run,got);
            c.time.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count());
        }
    }
    for (auto& c: cases) {
        std::sort(c.time.begin(),c.time.end());
        const double t = c.time[repeats/2];
        std::printf("%-10s %7.3f ms %6.2f GB/s  time %+6.2f%% (min %.3f ms)\n", c.name,1e3*t,w.size()*1e-9/t,
                    100*(t/cases[0].time[repeats/2]-1),1e3*c.time.front());
    }
}
