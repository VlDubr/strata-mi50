#!/usr/bin/env python3
"""Compare both MI50 weight expansion kernels with host half arithmetic.

The CPU simulates one thread at a time with the codebook already loaded.
Run mi50_f16_rows_hip.cpp separately to check HIP codegen and GPU barriers.
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "engine/src/dsv41_mi50"
CXX = os.environ.get("CXX", "c++")


def harness():
    def part(text, start, end):
        i = text.index(start)
        return text[i:text.index(end, i)]

    src = (SOURCE / "ds4_iq.cu").read_text(encoding="utf-8")
    header = (SOURCE / "ds4_iq.cuh").read_text(encoding="utf-8")
    mi = (SOURCE / "ds4_iq_hip_mi50.inc").read_text(encoding="utf-8")
    return "\n".join((
        PRELUDE,
        part(header, "constexpr int kQ5_K =", "/// The trellis types"),
        part(mi, "namespace mi50_iq {", "static int mode()"), "}",
        part(src, "template <int T>\nstruct Ty;", "// the type's codebook"),
        STAGE,
        part(src, "__device__ __forceinline__ uint32_t ld2(", "// 4 grid bytes"),
        part(src, "__device__ __forceinline__ int q3k_scale(", "// (q4k_scale from"),
        part(src, "template <int T>\n__device__ __forceinline__ void deq8(", "// ----"),
        part(src, "template <int T>\n__global__ void __launch_bounds__(kThreads) f16_rows_kernel",
             "__global__ void __launch_bounds__(kThreads) gather_f16_kernel"),
        TEST,
    ))


PRELUDE = r"""
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"
#define STRATA_USE_HIP 1
#define STRATA_EXPERIMENTAL_GFX906 1
#define __global__
#define __host__
#define __device__
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(n)
#define __forceinline__ inline
#define __popc __builtin_popcount
constexpr int kThreads = 256, cudaSuccess = 0;
struct { int x; } blockIdx, threadIdx, blockDim{kThreads}, gridDim{4096};
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
void __syncthreads() {}
float __half2float(_Float16 h) { return h; }
_Float16 __float2half_rn(float v) { return (_Float16) v; }
_Float16 __ushort_as_half(uint16_t u) { _Float16 h; std::memcpy(&h, &u, 2); return h; }
uint16_t __half_as_ushort(_Float16 h) { uint16_t u; std::memcpy(&u, &h, 2); return u; }
uint32_t iq1_codes(uint32_t, bool);
uint16_t iq1m_d(const uint8_t*);
int device = 0;
struct cudaDeviceProp { char gcnArchName[32]; };
int cudaGetDevice(int* d) { *d = device; return device < 0; }
int cudaGetDeviceProperties(cudaDeviceProp* p, int d) {
    const char* names[] = {"gfx906:sramecc+", "gfx1100", "gfx9060", "gfx906"};
    std::strcpy(p->gcnArchName, names[d]);
    return 0;
}
"""

STAGE = r"""
template<int T> void load_tab(uint32_t* tab) {
    if constexpr (Ty<T>::TAB > 0) {
        if (threadIdx.x == 0) {
            const auto* src = T == kIQ2_S ? iq2s_grid : T == kIQ2_XS ? iq2xs_grid : iq2xxs_grid;
            std::memcpy(tab, src, Ty<T>::TAB * sizeof(*tab));
        }
    }
}
"""

TEST = r"""
template<int T> void compare() {
    const int k = T == kQ3_K ? 2304 : 5120, n = T == kQ3_K ? 5120 : 2304;
    assert(mi50_f16_rows(T, k, n, k));
    assert(!mi50_f16_rows(T, n, k, n));
    assert(!mi50_f16_rows(T, k, n, k + 8));
    assert(!mi50_f16_rows(T, k, n + 1, k));
    std::mt19937 rng(T);
    std::vector<uint8_t> w(n * row_bytes_t<T>(k));
    for (auto& v : w) v = (uint8_t) rng();
    for (size_t i = T == kQ3_K ? 108 : 0; i < w.size(); i += Ty<T>::B)
        w[i + 1] = (uint8_t) ((w[i + 1] & 0x9f) | 0x10);
    std::vector<uint16_t> ref(n * k, 0x7e01), got(n * k, 0x7e02);
    for (blockIdx.x = 0; blockIdx.x < gridDim.x; ++blockIdx.x)
        for (threadIdx.x = 0; threadIdx.x < kThreads; ++threadIdx.x)
            f16_rows_kernel<T>(w.data(), k, n, ref.data(), k);
    for (blockIdx.x = 0; blockIdx.x < kMi50F16Blocks; ++blockIdx.x)
        for (threadIdx.x = 0; threadIdx.x < kMi50F16Threads; ++threadIdx.x)
            mi50_f16_rows_kernel<T>(w.data(), reinterpret_cast<uint4*>(got.data()));
    assert(ref == got);
}
int main(int argc, char**) {
    if (argc == 1) {
        assert(!mi50_f16_rows(kIQ2_S, 5120, 2304, 5120));
        return 0;
    }
    for (device = -1; device < 4; ++device)
        assert(mi50_f16_rows(kIQ2_XS, 5120, 2304, 5120) == (device == 0 || device == 3));
    device = 0;
    assert(!mi50_f16_rows(kQ4_K, 5120, 2304, 5120));
    compare<kIQ2_XXS>();
    compare<kIQ2_XS>();
    compare<kIQ2_S>();
    compare<kQ3_K>();
}
"""


@unittest.skipUnless(shutil.which(CXX), "requires a C++17 compiler with _Float16")
class Mi50Rows(unittest.TestCase):
    def test_expansion(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "rows.cpp"
            exe = Path(d) / "rows"
            src.write_text(harness(), encoding="utf-8")
            subprocess.run([CXX, "-std=c++17", "-O2", "-fno-strict-aliasing", "-fsanitize=undefined",
                            "-fno-sanitize-recover=all", "-I", ROOT / "engine/include",
                            src, "-o", exe], check=True)
            for mode in ("", "0", "10", "1"):
                with self.subTest(mode=mode):
                    args = [exe, "compare"] if mode == "1" else [exe]
                    subprocess.run(args, check=True, env=dict(os.environ, DS4_MI50_F16_ROWS=mode))


if __name__ == "__main__":
    unittest.main()
