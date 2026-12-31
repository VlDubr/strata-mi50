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
static int epoch;
template<int Site, class T> T source_lane(T x, int src) {
    // Identify each exchange by site and its visit within this lane.
    // The ninth 256-weight block is active in only half of each warp.
    static T value[2][48][512];
    static int sequence[512], tag[512];
    int i = threadIdx.x;
    if (tag[i] != epoch) { tag[i] = epoch; sequence[i] = 0; }
    int k = sequence[i]++;
    assert(i < blockDim.x && k < 48 && src >= 0 && src < blockDim.x);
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
    # Use ordinary pointers. Enable DPP in the simulation without relying on
    # a device compiler or invoking the architecture-specific barriers.
    kernels = kernels.replace("#if defined(__gfx906__)\nusing Weight", "#if 0\nusing Weight")
    kernels = kernels.replace("#if defined(__gfx906__) &&", "#if 0 &&")
    kernels = kernels.replace("#if defined(__gfx906__)", "#if 1")
    return PRELUDE + kernels + CHECK


CHECK = r"""
using namespace mi50_iq;

template<int T, int NE, int NT, bool Wave>
void simulate(Args a, bool original, float* buffer) {
    constexpr bool dn = T == kQ3_K;
    const int rows = original ? kRows : NT / (Wave && !dn ? 64 : 32);
    blockDim.x = original ? kThreads : NT;
    a.h = a.part = buffer;
    // Cover the last 16 rows of a real projection, including the last
    // partial iteration in down. The extra passes fill LDS and shuffles.
    for (int i = 16; i > 0; i -= rows) {
        blockIdx.x = ((dn ? kDim : kFf) - i) / rows;
        for (int wave = 0; wave < 9; ++wave) {
            ++epoch;
            for (threadIdx.x = 0; threadIdx.x < blockDim.x; ++threadIdx.x) {
                if constexpr (dn) {
                    if (original) down<NE>(a);
                    else if constexpr (Wave) quad_down<NE, NT, 1, true>(a);
                    else tune_down<NE, NT, 1, true>(a);
                } else {
                    if (original) gate<T, NE>(a);
                    else if constexpr (Wave) wave_gate<T, NE, NT, 1, true>(a);
                    else tune_gate<T, NE, NT, 1, true>(a);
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
    }
}
int main() {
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


if __name__ == "__main__":
    unittest.main()
