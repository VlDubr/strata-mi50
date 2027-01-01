"""Replay each decode wave on a CPU, including the MI50 DPP permutations.

Each pass supplies one more level of simulated shuffles. These checks cover
the lane mapping and arithmetic. Use mi50_gpu11_tune.py for real HIP timing,
full matrices, device barriers and the original packed GGML tables.
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

if __package__:
    from . import mi50_gpu11_tune as sweep
else:
    import mi50_gpu11_tune as sweep

CXX = os.environ.get("CXX", "c++")
ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "engine"

PRELUDE = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"
extern const uint32_t iq1s_grid_gpu[];  // unused for IQ2 and Q3_K
#define __global__
#define __host__
#define __device__
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(n)
#define __forceinline__ inline
#define __popc __builtin_popcount
#define __fmul_rn(x,y) ((x)*(y))
#define __fadd_rn(x,y) ((x)+(y))
#define __fsub_rn(x,y) ((x)-(y))
#define __fdiv_rn(x,y) ((x)/(y))
void __syncthreads() {}
struct Index { int x = 0, y = 0; };
Index blockIdx, threadIdx, blockDim;
using cudaStream_t = void*;
struct dim3 { int x,y; dim3(int a, int b) : x(a), y(b) {} };
int expected_grid;
using Kernel = void(*)();
Kernel selected;
bool probing = false;
template<class A>
void strata_ds4_launch(void (*kernel)(A), dim3 grid, int nt, int shared, cudaStream_t stream, const A& a) {
    if (probing) {
        assert(!selected && grid.y == 17 && !shared && !stream);
        selected = reinterpret_cast<Kernel>(kernel);
        return;
    }
    assert(nt == blockDim.x && shared == 0 && !stream);
    assert(grid.x == expected_grid && grid.y == 1);
    kernel(a);
}
struct uint2 { uint32_t x, y; };
struct int4 { int x, y, z, w; };
struct uint4 { uint32_t x, y, z, w; };
uint2 make_uint2(uint32_t x,uint32_t y) { return {x, y}; }
float __half2float(_Float16 h) { return h; }
_Float16 __ushort_as_half(uint16_t u) { _Float16 h; std::memcpy(&h, &u, 2); return h; }
int __float_as_int(float x) { int i; std::memcpy(&i, &x, 4); return i; }
float __int_as_float(int i) { float x; std::memcpy(&x, &i, 4); return x; }
int __dp4a(int a, int b, int c) {
    for (int j = 0; j < 4; ++j) c += (int8_t)(a >> (8*j)) * (int8_t)(b >> (8*j));
    return c;
}
uint32_t __builtin_amdgcn_perm(uint32_t hi, uint32_t lo, uint32_t sel) {
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        const unsigned int idx = (sel >> (8 * i)) & 255;
        assert(idx < 8);
        out |= (((idx < 4 ? lo : hi) >> (8 * (idx & 3))) & 255) << (8 * i);
    }
    return out;
}
static int epoch;
template<int Site, class T> T source_lane(T x, int src) {
    // Identify each exchange by site and its visit within this lane.
    // The Q5_K replay has up to 20 exchanges per block of 256
    // weights, the expert replay has up to 12. Both simulate nine.
    constexpr int visits = 20 * 9, threads = 768;
    static T value[2][visits][threads];
    static int sequence[threads], tag[threads];
    assert(blockDim.x <= threads);
    int i = threadIdx.x;
    if (tag[i] != epoch) { tag[i] = epoch; sequence[i] = 0; }
    int k = sequence[i]++;
    assert(i < blockDim.x && k < visits && src >= 0 && src < blockDim.x);
    value[epoch & 1][k][i] = x;
    return value[1 - (epoch & 1)][k][src];
}
inline int dpp(int mode) {
    const int lane = threadIdx.x;
    if (mode == 0x128 || mode == 0x12c)
        return (lane & ~15) + ((lane + 16 - (mode & 15)) & 15);
    assert(mode <= 255);
    return (lane & ~3) + ((mode >> (2 * (lane & 3))) & 3);
}
#define __builtin_amdgcn_mov_dpp(x,m,...) source_lane<__COUNTER__>((x), dpp(m))
#define __shfl_xor_sync(mask,val,k,...) source_lane<__COUNTER__>((val), threadIdx.x ^ (k))
#define __shfl_sync(mask,val,k,w) source_lane<__COUNTER__>((val), (threadIdx.x & ~((w)-1)) + (k))
"""


def harness():
    generated = sweep.source(ENGINE, quad=True)
    kernels = sweep.part(generated, "constexpr int kQ5_K =", "void check(hipError_t err)")
    kernels += (ENGINE / "src/dsv41_mi50/ds4_expert13.inc").read_text(encoding="utf-8")
    kernels += (ENGINE / "src/dsv41_mi50/ds4_iq17_expert.hpp").read_text(encoding="utf-8").replace("#pragma once", "")
    # Use ordinary pointers. Enable DPP in the simulation without relying on
    # a device compiler or invoking the architecture-specific barriers.
    kernels = kernels.replace("#if defined(__gfx906__)\nusing Weight", "#if 0\nusing Weight")
    kernels = kernels.replace("#if defined(__gfx906__) &&", "#if 0 &&")
    kernels = kernels.replace("#if defined(__gfx906__)", "#if 1")
    cu = (ENGINE / "src/dsv41_mi50/ds4_iq.cu").read_text(encoding="utf-8")
    selector = sweep.part(cu, "static bool mi50_decode(int bit)", '#include "ds4_iq_hip.inc"')
    return PRELUDE + kernels + PROBE + selector + CHECK


PROBE = r"""
// Run the actual host dispatcher with mixed-device and failed-query stubs.
// Record the selected specialization without executing a simulated wave.
#define STRATA_USE_HIP 1
#define STRATA_EXPERIMENTAL_GFX906 1
const int cudaSuccess = 0;
int device, cap;
int win_ne_cap() { return cap; }
struct cudaDeviceProp { const char* gcnArchName; };
int cudaGetDevice(int* d) { *d = device; return device < 0; }
int cudaGetDeviceProperties(cudaDeviceProp* p, int d) {
    const char* names[] = {"gfx906", "gfx90a", "gfx906:sramecc+:xnack-", "gfx9060"};
    if (d >= 4) return 1;
    p->gcnArchName = names[d];
    return 0;
}
void generic() { assert(!selected); selected = generic; }
template<int T, int NE> void launch_gu(const Args&, int, cudaStream_t) { generic(); }
template<int T, int NE> void launch_dn(const Args&, int, cudaStream_t) { generic(); }
#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
"""


CHECK = r"""
using namespace mi50_iq;

template<int T, int NE, int NT, bool Wave, bool Production = false, bool Expert = false, bool Q17 = false>
void simulate(Args a, bool original, float* buffer) {
    constexpr bool dn = T == kQ3_K;
    const int rows = original ? kRows : NT / ((Expert || Q17) && dn ? 16 : Wave && !dn ? 64 : 32);
    blockDim.x = original ? kThreads : NT;
    a.h = a.part = buffer;
    expected_grid = (dn ? kDim : kFf) / rows;
    // Cover the last 16 rows of a real projection, including the last
    // partial iteration in down. The extra passes fill LDS and shuffles.
    for (int i = 16; i > 0; i -= rows) {
        blockIdx.x = ((dn ? kDim : kFf) - i) / rows;
        for (int wave = 0; wave < 9; ++wave) {
            ++epoch;
            for (threadIdx.x = 0; threadIdx.x < blockDim.x; ++threadIdx.x) {
                if constexpr (Q17) {
                    static_assert(T == kQ3_K);
                    if constexpr (NE == 1) mi50_iq17::launch_down17<1, 3>(a, 1, nullptr);
                    else mi50_iq17::launch_down17<2, 1>(a, 1, nullptr);
                } else if constexpr (Expert) {
                    launch_expert13<T, NE>(a, 1, nullptr);
                } else if constexpr (Production) {
                    launch_decode<T, NE>(a, 1, nullptr);
                } else if constexpr (dn) {
                    if (original) down<NE>(a);
                    else if constexpr (Wave) quad_down<NE, NT, 1, true>(a);
                    else tune_down<NE, NT, 1, true>(a);
                } else {
                    if (original) reference_gate<T, NE>(a);
                    else if constexpr (Wave) wave_gate<T, NE, NT, 1, true>(a);
                    else gate<T, NE, NT, 1, true>(a);
                }
            }
        }
    }
}

template<int T, int NE>
void test() {
    constexpr int n = T == kQ3_K ? kDim : kFf;
    constexpr int k = T == kQ3_K ? kFf : kDim;
    constexpr size_t matrix = n * (k / 256) * Ty<T>::B;
    std::mt19937 gen(1214 + T + NE);
    std::vector<uint8_t> bytes(2 * matrix);
    for (auto& b : bytes) b = (uint8_t) gen();
    for (size_t j = T == kQ3_K ? 108 : 0; j < bytes.size(); j += Ty<T>::B) {
        uint16_t scale = 0x0b00u + gen() % 0x800;
        std::memcpy(&bytes[j], &scale, sizeof(scale));
    }
    const unsigned long long ptr = (unsigned long long) bytes.data();
    int start[] = {0, 2};
    const int entries[] = {3, 12}, count = 1;
    std::vector<int4> q(16 * k / 16);
    std::vector<float> d(16 * k / 32);
    for (auto& v : q) v = {(int) gen(), (int) gen(), (int) gen(), (int) gen()};
    for (auto& v : d) v = .002f + .00001f * (float) (gen() % 200);
    Args a{};
    a.tr[1] = matrix;
    a.plan_ptr = NE == 1 ? &ptr : nullptr;
    a.grp_ptr = NE == 2 ? &ptr : nullptr;
    a.grp_start = start; a.grp_ent = entries; a.n_groups = &count;
    a.xq = a.hq = (int8_t*) q.data(); a.xd = a.hd = d.data(); a.limit = 10.0f;
    std::vector<float> ref(n * 16, -1000.f), got(ref.size());
    for (int size = 1; size <= NE; ++size) {
        start[1] = size;
        std::fill(ref.begin(), ref.end(), -1000.f);
        simulate<T, NE, 256, false>(a, true, ref.data());
        for (int i = 0; i < (int) ref.size(); ++i) {
            bool live = (NE == 1 ? i / n == 0 : (i / n == 3 || (size == 2 && i / n == 12))) && i % n >= n - 16;
            assert(std::isfinite(ref[i]) && (ref[i] != -1000.f) == live);
        }
#define TRY(nt,w) do { \
    std::fill(got.begin(), got.end(), -1000.f); \
    simulate<T, NE, nt, w>(a, false, got.data()); \
    assert(std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0); \
} while (false)
        TRY(64, false); TRY(128, false); TRY(256, false); TRY(512, false);
        TRY(64, true); TRY(128, true); TRY(256, true); TRY(512, true);
#undef TRY
        if constexpr (T != kIQ2_XS || NE != 1) {
            constexpr int nt = T == kQ3_K ? 128 : T == kIQ2_XS ? 512 : 256;
            std::fill(got.begin(), got.end(), -1000.f);
            simulate<T, NE, nt, false, true>(a, false, got.data());
            assert(std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0);
        }
        std::fill(got.begin(), got.end(), -1000.f);
        constexpr int expert_nt = T == kIQ2_XS && NE == 2 ? 512 : 256;
        simulate<T, NE, expert_nt, false, false, true>(a, false, got.data());
        assert(std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0);
        if constexpr (T == kQ3_K) {
            std::fill(got.begin(), got.end(), -1000.f);
            simulate<T, NE, 256, false, false, false, true>(a, false, got.data());
            assert(std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0);
        }
    }
}
template<int T>
void probe(Args a, int ne, Kernel expect) {
    selected = nullptr;
    if constexpr (T == kQ3_K) dn_ne<T>(a, 17, ne, nullptr);
    else gu_ne<T>(a, 17, ne, nullptr);
    assert(selected == expect);
}

int main(int argc, char** argv) {
    if (argc >= 3 && argc <= 5) {
        probing = true;
        const int iq = std::atoi(argv[1]), flags = std::atoi(argv[2]);
        const bool expert = argc >= 4 && std::atoi(argv[3]) == 1;
        const bool q17 = argc >= 5 && std::atoi(argv[4]) == 1;
        assert(expert13() == expert);
        assert(mi50_iq17::enabled() == q17);
        Args a{};
        a.n_embd = 5120; a.n_ff = 2304;
        for (int d : {0, 1, 2, 3, 4, -1, 0}) {
            device = d;
            const int use = (d == 0 || d == 2) && iq == 3 ? flags : 0;
            const auto one = (iq & 1) ? (Kernel) gate<kIQ2_XXS, 1> : generic;
            const auto two = (iq & 1) ? (Kernel) gate<kIQ2_XXS, 2> : generic;
            const auto xs1 = (iq & 1) ? (Kernel) gate<kIQ2_XS, 1> : generic;
            const auto xs2 = (iq & 1) ? (Kernel) gate<kIQ2_XS, 2> : generic;
            const auto q1 = (iq & 2) ? (Kernel) down<1> : generic;
            const auto q2 = (iq & 2) ? (Kernel) down<2> : generic;
            cap = 4;
            const auto xx1 = expert ? (Kernel) gate<kIQ2_XXS, 1, 256, 5, true, true> : (Kernel) gate<kIQ2_XXS, 1, 256, 5, true>;
            const auto xx2 = expert ? (Kernel) gate<kIQ2_XXS, 2, 256, 1, false, true> : (Kernel) gate<kIQ2_XXS, 2, 256, 1, false>;
            const auto xs = expert ? (Kernel) gate<kIQ2_XS, 2, 512, 1, false, true> : (Kernel) gate<kIQ2_XS, 2, 512, 1, false>;
            const auto dn1 = expert ? (q17 ? (Kernel) mi50_iq17::down17<1, 3> : (Kernel) down16<1>)
                                    : (Kernel) quad_down<1, 128, 1, false>;
            const auto dn2 = expert ? (q17 ? (Kernel) mi50_iq17::down17<2, 1> : (Kernel) down16<2>)
                                    : (Kernel) quad_down<2, 128, 1, false>;
            probe<kIQ2_XXS>(a, 1, (use & 2) ? xx1 : one);
            probe<kIQ2_XXS>(a, 2, (use & 2) ? xx2 : two);
            probe<kIQ2_XS>(a, 1, expert && (use & 2) ? (Kernel) gate<kIQ2_XS, 1, 256, 1, true, true> : xs1);
            probe<kIQ2_XS>(a, 2, (use & 2) ? xs : xs2);
            probe<kQ3_K>(a, 1, (use & 1) ? dn1 : q1);
            probe<kQ3_K>(a, 2, (use & 1) ? dn2 : q2);
            probe<kIQ2_XXS>(a, 3, generic);
            probe<kQ3_K>(a, 3, generic);
            Args other = a;
            other.n_ff -= 256;
            probe<kIQ2_XXS>(other, 2, generic);
            other = a; other.n_embd -= 256;
            probe<kQ3_K>(other, 1, generic);
            cap = 1;
            probe<kIQ2_XXS>(a, 2, one);
            probe<kIQ2_XS>(a, 2, xs1);
            probe<kQ3_K>(a, 2, (use & 1) ? dn1 : q1);
        }
        return 0;
    }
    test<kIQ2_XXS, 1>(); test<kIQ2_XXS, 2>();
    test<kIQ2_XS, 1>(); test<kIQ2_XS, 2>();
    test<kQ3_K, 1>(); test<kQ3_K, 2>();
}
"""


@unittest.skipUnless(shutil.which(CXX), "requires a C++17 compiler with _Float16")
class GPUDecodeTest(unittest.TestCase):
    def test_wave_replay(self):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "decode"
            flags = ["-fsanitize=undefined", "-fno-sanitize-recover=all"] if os.environ.get("UBSAN") else []
            subprocess.run([CXX, "-std=c++17", "-O1", "-fno-strict-aliasing", *flags,
                            "-I", ENGINE / "include", "-x", "c++", "-", "-o", str(exe)],
                           input=harness(), text=True, check=True)
            subprocess.run([exe], check=True)
            for iq in range(4):
                for flag in (None, "0", "1", "2", "3", "4", "12", "x"):
                    env = dict(os.environ, DS4_MI50_IQ=str(iq))
                    env.pop("DS4_MI50_DECODE", None)
                    if flag is not None:
                        env["DS4_MI50_DECODE"] = flag
                    expected = flag if flag in ("1", "2", "3") else "0"
                    for expert in (None, "0", "1", "2", "10", "x"):
                        env.pop("DS4_MI50_EXPERT13", None)
                        if expert is not None:
                            env["DS4_MI50_EXPERT13"] = expert
                        for q17 in (None, "0", "1", "2", "10", "x"):
                            env.pop("DS4_MI50_IQ17", None)
                            if q17 is not None:
                                env["DS4_MI50_IQ17"] = q17
                            subprocess.run([exe, str(iq), expected, str(int(expert == "1")),
                                            str(int(q17 == "1"))], env=env, check=True)


if __name__ == "__main__":
    unittest.main()
