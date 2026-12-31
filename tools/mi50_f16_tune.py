#!/usr/bin/env python3
"""Screen 1214 weight expansion kernels on an idle gfx906 device.

python3 tools/mi50_f16_tune.py --root . --device 0

The generated translation unit reuses the engine's GGML header, decoder
and original f16_rows_kernel. Only the four model formats are instantiated.
Each timed candidate must match every half bit on the same input first.
The measurements cover one matrix at a time and exclude host transfers.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


def source(engine):
    folder = engine / "src/dsv41_mi50"
    cu = (folder / "ds4_iq.cu").read_text(encoding="utf-8")
    header = (folder / "ds4_iq.cuh").read_text(encoding="utf-8")
    shapes = (folder / "ds4_iq_hip_mi50.inc").read_text(encoding="utf-8")

    def part(text, start, end):
        i = text.index(start)
        return text[i:text.index(end, i)]

    return "\n".join((
        cu.splitlines()[0], cu.splitlines()[1], PRELUDE,
        part(header, "constexpr int kQ5_K =", "/// The trellis types"),
        part(shapes, "constexpr int kDim =", "constexpr int kRows"),
        part(cu, "constexpr int kWarps =", "// 4 grid bytes"),
        part(cu, "__device__ __forceinline__ uint32_t iq1_codes(", "// (q4k_scale from"),
        part(cu, "template <int T>\n__device__ __forceinline__ void deq8(", "// ----"),
        part(cu, "template <int T>\n__global__ void __launch_bounds__(kThreads) f16_rows_kernel",
             "\n}"), "}",
        part(cu, "static unsigned grid_for(", "\n}"), "}",
        KERNEL, RUNNER,
    ))


PRELUDE = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
namespace {
"""

KERNEL = r"""
constexpr int groups = kDim * kFf / 8;

// Read eight 3-bit codes using pairs of aligned halfwords. Keep the same
// scale expression, signed integer values and FP32-to-half conversion.
__device__ __forceinline__ void q3_packed(const uint8_t* w, int i, float* vals) {
    const uint8_t* b = w + (i >> 5) * Ty<kQ3_K>::B;
    const int p = i & 3, ib = (i >> 2) & 7, n = ib >> 2, jj = ib & 3;
    const float dl = h2f(b + 108) * (float) q3k_scale(b + 96, 8 * n + 2 * jj + (p >> 1));
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint8_t* q = b + 8 * p + j * 4;
        const unsigned lo = (ld2(q + 32 + 32 * n) >> (2 * jj)) & 0x03030303u;
        const unsigned hi = ((~ld2(q) >> ib) & 0x01010101u) * 0xfcu;
#pragma unroll
        for (int t = 0; t < 4; ++t)
            vals[4 * j + t] = dl * (float) (int8_t) ((lo | hi) >> (t * 8));
    }
}

// MODE 0 uses staged tables, 1 reads the global table (packed Q3_K),
// 2 uses the original row addressing with a compile-time fixed width.
template<int T, int NT, int PASSES, bool UNROLL, bool LOCAL, int MODE>
__global__ void __launch_bounds__(NT) expand(const uint8_t* __restrict__ w, uint4* __restrict__ out) {
    static_assert(groups % (NT * PASSES) == 0);
    constexpr int K = T == kQ3_K ? kFf : kDim;
    constexpr int size = MODE == 1 || Ty<T>::TAB == 0 ? 1 : Ty<T>::TAB;
    __shared__ __align__(16) uint32_t staged[size];
    const uint32_t* tab = staged;
    if constexpr (Ty<T>::TAB > 0) {
        if constexpr (MODE == 1) {
            if constexpr (T == kIQ2_XXS) tab = (const uint32_t*) iq2xxs_grid;
            if constexpr (T == kIQ2_XS) tab = (const uint32_t*) iq2xs_grid;
            if constexpr (T == kIQ2_S) tab = (const uint32_t*) iq2s_grid;
        } else {
            load_tab<T>(staged);
            __syncthreads();
        }
    }
    const int base = blockIdx.x * (LOCAL ? NT * PASSES : NT) + threadIdx.x;
    constexpr int stride = LOCAL ? NT : groups / PASSES;
    const auto write_group = [&](int i) {
        float vals[8];
        if constexpr (MODE == 1 && T == kQ3_K) {
            q3_packed(w, i, vals);
        } else if constexpr (MODE == 2) {
            const int r = i / (K / 8), q = i % (K / 8);
            deq8<T>(w + r * row_bytes_t<T>(K), q >> 2, q & 3, tab, vals);
        } else {
            deq8<T>(w, i >> 2, i & 3, tab, vals);
        }
        union { uint4 v; uint16_t h[8]; } u;
#pragma unroll
        for (int j = 0; j < 8; ++j) u.h[j] = __half_as_ushort(__float2half_rn(vals[j]));
        out[i] = u.v;
    };
    if constexpr (UNROLL) {
#pragma unroll
        for (int p = 0; p < PASSES; ++p) write_group(base + p * stride);
    } else {
#pragma unroll 1
        for (int p = 0; p < PASSES; ++p) write_group(base + p * stride);
    }
}

template<int T, int NT, int P, bool U, bool L, int M>
void candidate(const uint8_t* w, uint16_t* out) {
    expand<T, NT, P, U, L, M><<<groups / (NT * P), NT>>>(w, reinterpret_cast<uint4*>(out));
}
template<int T>
void reference(const uint8_t* w, uint16_t* out) {
    constexpr int k = T == kQ3_K ? kFf : kDim, n = T == kQ3_K ? kDim : kFf;
    f16_rows_kernel<T><<<grid_for(groups), kThreads>>>(w, k, n, out, k);
}
"""

RUNNER = r"""
void check(hipError_t err) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(err));
        std::exit(1);
    }
}
struct Trial {
    const char* name;
    void (*run)(const uint8_t*, uint16_t*);
    std::vector<float> us;
};
template<int T> void screen(const char* type, int samples, int launches) {
    // Name fields are mode, threads, passes, unroll, contiguous work per CTA.
#define V(m,t,p,u,l) {#m "-" #t "-" #p "-" #u "-" #l, candidate<T,t,p,u,l,m>, {}}
    std::vector<Trial> cases = {
        {"reference", reference<T>, {}},
        V(0,256,5,0,0), V(0,256,1,1,0), V(0,128,1,1,0),
        V(0,256,2,1,0), V(0,256,2,1,1), V(0,128,2,1,1),
        V(0,256,4,0,1), V(0,256,4,1,1), V(0,128,4,1,1),
        V(1,64,1,1,0), V(1,128,1,1,0), V(1,256,1,1,0),
        V(1,128,2,1,1), V(1,256,2,1,1), V(1,256,4,1,1),
        V(2,256,1,1,0), V(2,256,2,1,1),
    };
#undef V
    std::mt19937 rng(1214 + T);
    std::vector<uint8_t> bytes(groups / 32 * Ty<T>::B);
    for (auto& v : bytes) v = (uint8_t) rng();
    for (size_t i = T == kQ3_K ? 108 : 0; i < bytes.size(); i += Ty<T>::B)
        bytes[i + 1] = (uint8_t) ((bytes[i + 1] & 0x9f) | 0x10);
    constexpr size_t count = groups * 8, pad = 32;
    std::vector<uint16_t> ref(count + pad * 2, 0xffff), got(ref.size());
    const size_t size = ref.size() * sizeof(uint16_t);
    uint8_t* w;
    uint16_t* storage;
    check(hipMalloc(&w, bytes.size()));
    check(hipMalloc(&storage, size));
    check(hipMemcpy(w, bytes.data(), bytes.size(), hipMemcpyHostToDevice));
    uint16_t* dst = storage + pad;
    for (auto& c : cases) {
        check(hipMemset(storage, 0xff, size));
        c.run(w, dst);
        check(hipGetLastError());
        check(hipMemcpy(got.data(), storage, size, hipMemcpyDeviceToHost));
        if (&c == &cases.front()) {
            if (std::find(got.begin() + pad, got.end() - pad, 0xffff) != got.end() - pad) {
                std::fprintf(stderr, "reference has unwritten values\n");
                std::exit(1);
            }
            std::copy(got.begin() + pad, got.end() - pad, ref.begin() + pad);
        }
        const auto bad = std::mismatch(got.begin(), got.end(), ref.begin());
        if (bad.first != got.end()) {
            std::fprintf(stderr, "%s %s mismatch at %td, %04x vs %04x\n", type, c.name,
                         bad.first - got.begin() - (std::ptrdiff_t) pad, *bad.first, *bad.second);
            std::exit(1);
        }
    }
    hipEvent_t start, stop;
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));
    std::vector<Trial*> order;
    for (auto& c : cases) order.push_back(&c);
    // Rotate the order deterministically and discard one warm-up round.
    for (int r = -1; r < samples; ++r) {
        std::shuffle(order.begin(), order.end(), rng);
        for (Trial* c : order) {
            check(hipEventRecord(start, nullptr));
            for (int j = 0; j < launches; ++j) c->run(w, dst);
            check(hipEventRecord(stop, nullptr));
            check(hipEventSynchronize(stop));
            check(hipGetLastError());
            float ms = 0;
            check(hipEventElapsedTime(&ms, start, stop));
            if (r >= 0) c->us.push_back(ms * 1000.f / launches);
        }
    }
    for (auto& c : cases) std::sort(c.us.begin(), c.us.end());
    const auto median = [&](const Trial* c) { return c->us[samples / 2]; };
    const float base = median(&cases.front());
    std::sort(order.begin(), order.end(), [&](Trial* a, Trial* b) { return median(a) < median(b); });
    for (const Trial* c : order)
        std::printf("%-8s %-15s %9.3f %9.3f %9.3f %+8.2f%% exact=%zu\n", type, c->name,
                    median(c), c->us.front(), c->us.back(), 100.f * (median(c) / base - 1.f), count);
    std::fflush(stdout);
    check(hipEventDestroy(start));
    check(hipEventDestroy(stop));
    check(hipFree(storage));
    check(hipFree(w));
}
}  // namespace
int main(int argc, char** argv) {
    if (argc != 4) return 2;
    const int dev = std::atoi(argv[1]), samples = std::atoi(argv[2]), launches = std::atoi(argv[3]);
    if (samples < 1 || !(samples & 1) || launches < 1) return 2;
    check(hipSetDevice(dev));
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, dev));
    if (std::strncmp(prop.gcnArchName, "gfx906", 6) || (prop.gcnArchName[6] && prop.gcnArchName[6] != ':')) return 2;
    std::printf("%s GPU%d, %d samples x %d calls, timing in us\n", prop.gcnArchName, dev, samples, launches);
    std::puts("mode 0 flat + LDS, 1 direct IQ2 / packed Q3, 2 fixed rows + LDS");
    std::puts("type     mode-nt-p-u-l      median       min       max    delta");
    screen<kIQ2_XXS>("IQ2_XXS", samples, launches);
    screen<kIQ2_XS>("IQ2_XS", samples, launches);
    screen<kIQ2_S>("IQ2_S", samples, launches);
    screen<kQ3_K>("Q3_K", samples, launches);
}
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd(), help="repository or engine directory")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--samples", type=int, default=7, help="odd number of measured rounds")
    p.add_argument("--launches", type=int, default=64)
    p.add_argument("--hipcc", default=shutil.which("hipcc") or "/opt/rocm/bin/hipcc")
    p.add_argument("--emit", type=Path, help="only write the standalone .cu source")
    args = p.parse_args()
    if args.samples < 1 or args.samples % 2 == 0 or args.launches < 1 or args.device < 0:
        p.error("use an odd positive sample count, positive launch count and nonnegative device")
    engine = args.root.resolve()
    if (engine / "engine").is_dir():
        engine = engine / "engine"
    unit = source(engine)
    if args.emit:
        args.emit.write_text(unit, encoding="utf-8")
        return
    with tempfile.TemporaryDirectory() as tmp:
        cu, exe = Path(tmp) / "rows.cu", Path(tmp) / "rows"
        cu.write_text(unit, encoding="utf-8")
        start = time.monotonic()
        subprocess.run([args.hipcc, "-O3", "-std=c++17", "--offload-arch=gfx906", "-x", "hip",
                        "-DSTRATA_USE_HIP=1", "-DSTRATA_EXPERIMENTAL_GFX906=1",
                        "-I", engine / "include/strata/hip_compat", "-I", engine / "third_party/ggml",
                        cu, "-o", exe], check=True)
        print(f"Compiled {len(unit)} chars in {time.monotonic() - start:.2f} s", file=sys.stderr)
        subprocess.run([exe, str(args.device), str(args.samples), str(args.launches)], check=True)


if __name__ == "__main__":
    main()
