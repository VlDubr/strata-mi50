#!/usr/bin/env python3
"""Screen FP32 router tiles with the engine's original GEMV as the control.

python3 tools/mi50_router_tune.py --root . --build-only /tmp/route
/tmp/route 0 7 12 637

The binary takes a HIP device index, odd sample count, launches per
sample and token count. All variants must pass the bit comparison first.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


def source(engine, host=False):
    folder = engine / "src/dsv41_mi50"
    cu = (folder / "ds4_kernels.cu").read_text(encoding="utf-8")
    inc = (folder / "ds4_router_mi50.inc").read_text(encoding="utf-8")

    def function(start):
        i = cu.index(start)
        return cu[i:cu.index("\n}", i) + 2]

    return "\n".join((
        *cu.splitlines()[:2], COMMON, HOST if host else '#include "ds4_launch.h"',
        "namespace {", "constexpr int kThreads = 256;",
        function("__device__ __forceinline__ float warp_sum(float"),
        function("__global__ void __launch_bounds__(kThreads) gemv_f32_kernel("),
        inc, RUNNER,
    ))


COMMON = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
"""

HOST = r"""
#define HOST_TEST
#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(n)
using cudaStream_t = void*;
struct float4 { float x, y, z, w; };
struct dim3 { int x, y; dim3(int a=1, int b=1): x(a), y(b) {} };
dim3 blockIdx, threadIdx;
int reduction;
float __shfl_xor_sync(unsigned, float v, int o) {
    // Visit lanes from 31 to 0. Only the upper XOR partner contributes
    // to the lane-0 result, so every value on its path is ready.
    static float slot[64][5][32];
    if (o == 16) ++reduction;
    const int lane = threadIdx.x & 31;
    float* group = slot[reduction][__builtin_ctz(o)];
    group[lane] = v;
    return group[lane ^ o];
}
template<class Kernel, class... Args>
void strata_ds4_launch(Kernel f, dim3 grid, int nt, int, cudaStream_t, Args... args) {
    for (blockIdx.y = 0; blockIdx.y < grid.y; ++blockIdx.y)
        for (blockIdx.x = 0; blockIdx.x < grid.x; ++blockIdx.x)
            for (threadIdx.x = nt - 1; threadIdx.x >= 0; --threadIdx.x) {
                reduction = -1;
                f(args...);
            }
}
"""

RUNNER = r"""
using Call = void (*)(const float*, const float*, int, float*, cudaStream_t);
void reference(const float* w, const float* x, int t, float* y, cudaStream_t s) {
    strata_ds4_launch(gemv_f32_kernel, dim3(384 / (kThreads / 32), t), kThreads, 0, s, w, x, 384, 5120, y, 1024);
}
struct Trial { const char* name; Call run; std::vector<float> us; };
#ifndef HOST_TEST
void check(hipError_t code) {
    if (code != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(code));
        std::exit(1);
    }
}
#endif
void screen(int t, int samples, int launches) {
#define V(r,c,b,a) {#r "x" #c "-" #b "-" #a, mi50_router<r,c,b,a>, {}}
#define BOTH(r,c,b) V(r,c,b,0), V(r,c,b,1)
#define GRID(r,c) BOTH(r,c,128), BOTH(r,c,256)
    std::vector<Trial> cases = {
        {"reference", reference, {}},
        GRID(1,4), GRID(1,8), GRID(2,2), GRID(2,4), GRID(2,8),
        GRID(4,2), GRID(4,4), GRID(4,8), GRID(8,2),
    };
#undef GRID
#undef BOTH
#undef V
    std::vector<float> w(384 * 5120), x(t * 5120);
    std::mt19937 rng(1214 + t);
    for (auto* a : {&w, &x})
        for (auto& f : *a) f = (int(rng() & 0x1ffffffu) - 0x1000000) * 0x1p-24f;
    constexpr int pad = 32;
    std::vector<float> ref(t * 1024 + pad * 2), got(ref.size());
    const size_t bytes = ref.size() * sizeof(float);
    std::memset(ref.data(), 0xff, bytes);
#ifdef HOST_TEST
    float *dw = w.data(), *dx = x.data(), *dy = got.data();
#else
    float *dw, *dx, *dy;
    check(hipMalloc(&dw, w.size() * sizeof(float)));
    check(hipMalloc(&dx, x.size() * sizeof(float)));
    check(hipMalloc(&dy, bytes));
    check(hipMemcpy(dw, w.data(), w.size() * sizeof(float), hipMemcpyHostToDevice));
    check(hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
#endif
    for (auto& c : cases) {
#ifdef HOST_TEST
        std::memset(dy, 0xff, bytes);
#else
        check(hipMemset(dy, 0xff, bytes));
#endif
        c.run(dw, dx, t, dy + pad, nullptr);
#ifndef HOST_TEST
        check(hipGetLastError());
        check(hipMemcpy(got.data(), dy, bytes, hipMemcpyDeviceToHost));
#endif
        if (&c == &cases.front()) {
            for (int j = 0; j < t; ++j)
                for (int i = 0; i < 384; ++i) {
                    const int at = pad + j * 1024 + i;
                    if (!std::isfinite(got[at])) std::exit(1);
                    ref[at] = got[at];
                }
        }
        if (std::memcmp(ref.data(), got.data(), bytes)) {
            for (size_t i = 0; i < ref.size(); ++i)
                if (std::memcmp(&ref[i], &got[i], sizeof(float))) {
                    std::fprintf(stderr, "%s mismatch T=%d at %zu: %a vs %a\n", c.name, t, i, got[i], ref[i]);
                    std::exit(1);
                }
        }
    }
    std::printf("T=%d, %zu variants exact over %d scores and all guard words\n", t, cases.size()-1, t*384);
#ifndef HOST_TEST
    std::vector<Trial*> order;
    for (auto& c : cases) order.push_back(&c);
    hipEvent_t start, stop;
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));
    for (int i = -1; i < samples; ++i) {
        std::shuffle(order.begin(), order.end(), rng);
        for (Trial* c : order) {
            check(hipEventRecord(start, nullptr));
            for (int j = 0; j < launches; ++j) c->run(dw, dx, t, dy + pad, nullptr);
            check(hipEventRecord(stop, nullptr));
            check(hipEventSynchronize(stop));
            check(hipGetLastError());
            float ms = 0;
            check(hipEventElapsedTime(&ms, start, stop));
            if (i >= 0) c->us.push_back(ms * 1000.f / launches);
        }
    }
    for (auto& c : cases) std::sort(c.us.begin(), c.us.end());
    const auto median = [&](const Trial* c) { return c->us[samples / 2]; };
    const float base = median(&cases.front());
    std::sort(order.begin(), order.end(), [&](Trial* a, Trial* b) { return median(a) < median(b); });
    std::puts("rows x tokens, threads, token-X; median/min/max in us; delta vs reference");
    for (const Trial* c : order)
        std::printf("%-13s %10.3f %10.3f %10.3f %+8.2f%%\n", c->name, median(c),
                    c->us.front(), c->us.back(), 100.f * (median(c) / base - 1.f));
    check(hipEventDestroy(start));
    check(hipEventDestroy(stop));
    check(hipFree(dy));
    check(hipFree(dx));
    check(hipFree(dw));
#endif
}
}  // namespace
int main(int argc, char** argv) {
#ifdef HOST_TEST
    for (int n : {8, 9}) screen(n, 0, 0);
#else
    if (argc != 5) return 2;
    const int dev = std::atoi(argv[1]), samples = std::atoi(argv[2]), launches = std::atoi(argv[3]), t = std::atoi(argv[4]);
    if (samples < 1 || !(samples & 1) || launches < 1 || t < 1 || t > 4096) return 2;
    check(hipSetDevice(dev));
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, dev));
    if (std::strncmp(prop.gcnArchName, "gfx906", 6) || (prop.gcnArchName[6] && prop.gcnArchName[6] != ':')) return 2;
    std::printf("%s GPU%d, %d samples x %d calls\n", prop.gcnArchName, dev, samples, launches);
    screen(t, samples, launches);
#endif
}
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd(), help="repository or engine directory")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--samples", type=int, default=7)
    p.add_argument("--launches", type=int, default=12)
    p.add_argument("--tokens", type=int, default=637)
    p.add_argument("--hipcc", default=shutil.which("hipcc") or "/opt/rocm/bin/hipcc")
    p.add_argument("--host", action="store_true", help="check the tile mapping on CPU only")
    p.add_argument("--cxx", default="c++")
    output = p.add_mutually_exclusive_group()
    output.add_argument("--emit", type=Path, help="write the generated source only")
    output.add_argument("--build-only", type=Path, help="produce a binary without opening a device")
    args = p.parse_args()
    engine = args.root.resolve()
    if (engine / "engine").is_dir():
        engine = engine / "engine"
    unit = source(engine, args.host)
    if args.emit:
        args.emit.write_text(unit, encoding="utf-8")
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / ("router.cpp" if args.host else "router.cu")
        exe = args.build_only or Path(tmp) / "router"
        path.write_text(unit, encoding="utf-8")
        flags = ([args.cxx, "-march=native", "-fno-strict-aliasing", "-fsanitize=undefined",
                  "-fno-sanitize-recover=all"] if args.host else
                 [args.hipcc, "--offload-arch=gfx906", "-x", "hip", "-DSTRATA_USE_HIP=1",
                  "-DSTRATA_EXPERIMENTAL_GFX906=1", "-I", engine / "include/strata/hip_compat",
                  "-I", engine / "src/dsv41_mi50"])
        start = time.monotonic()
        subprocess.run([*flags, "-std=c++17", "-O3", path, "-o", exe], check=True)
        print(f"Compiled in {time.monotonic() - start:.2f} s", file=sys.stderr)
        if not args.build_only:
            subprocess.run([exe, str(args.device), str(args.samples), str(args.launches),
                            str(args.tokens)], check=True)


if __name__ == "__main__":
    main()
