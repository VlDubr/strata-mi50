#!/usr/bin/env python3
"""Build a standalone HIP probe for the 1214 Q5_K decode projections.

python3 tools/mi50_gemv12.py --emit /tmp/mi50.cu
hipcc -std=c++17 -O3 -x hip --offload-arch=gfx906 -DSTRATA_USE_HIP=1 \
    -DSTRATA_EXPERIMENTAL_GFX906=1 -Iengine/include/strata/hip_compat \
    -Iengine/third_party/ggml /tmp/mi50.cu -o /tmp/mi50
/tmp/mi50 0 7 24

Use --selected with --emit to compare only the deployed kernels and the reference.
The first argument selects a single idle gfx906 device. The head test
covers 16,384 of 129,280 rows to limit device memory pressure. Matrix
generation, activation rounding and host copies are outside the timings.
"""
import argparse
from pathlib import Path


def source(engine, selected=False):
    folder = engine / "src/dsv41_mi50"
    cu = (folder / "ds4_iq.cu").read_text(encoding="utf-8")
    header = (folder / "ds4_iq.cuh").read_text(encoding="utf-8")
    inc = (folder / "ds4_iq_hip_mi50.inc").read_text(encoding="utf-8")
    candidate = (folder / "ds4_gemv12.inc").read_text(encoding="utf-8")
    launch = (folder / "ds4_launch.h").read_text(encoding="utf-8").replace("#pragma once", "")

    def cut(code, start, end):
        a = code.index(start)
        return code[a:code.index(end, a)]

    runner = RUNNER
    if selected:
        runner = runner.replace(cut(runner, "#define V(", "#undef V") + "#undef V", SELECTED)
    return "\n".join((
        cu.splitlines()[0], cu.splitlines()[1], launch, PRELUDE,
        cut(header, "constexpr int kQ5_K =", "/// The trellis types"),
        cut(header, "struct MvJob {", "bool mv(const MvJob*"),
        cut(cu, "constexpr int kWarps =", "// values [8 p"),
        cut(cu, "__device__ __forceinline__ float warp_sum(", "__device__ __forceinline__ float swiglu("),
        cut(cu, "constexpr int kMaxJobs =", "// ---------------------------------------------------------------- the prompt sets"),
        "namespace mi50_iq {", cut(inc, "__device__ __forceinline__ float reduce_gate(", "template <int T, int NE, int NT ="), "}",
        candidate, runner,
    ))


PRELUDE = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
namespace {
"""


SELECTED = r"""
    std::vector<Trial> cases = {
        {"reference", submit<NC, kThreads, -1>, {}},
        {"selected", submit<NC, kThreads, -2>, {}},
    };
"""


RUNNER = r"""
void check(hipError_t err) {
    if (err == hipSuccess) return;
    std::fprintf(stderr, "%s\n", hipGetErrorString(err));
    std::exit(1);
}

template<class T> T* upload(const std::vector<T>& src) {
    T* dev;
    check(hipMalloc(&dev, src.size() * sizeof(T)));
    check(hipMemcpy(dev, src.data(), src.size() * sizeof(T), hipMemcpyHostToDevice));
    return dev;
}

struct Trial {
    const char* mode;
    void (*run)(const Jobs&, int nj, int n);
    std::vector<float> times;
};

template<int NC, int NT, int M, int K = 0>
void submit(const Jobs& jobs, int nj, int n) {
    const dim3 grid((n + NT/32 - 1) / (NT/32), nj);
    if constexpr (M == -2) {
        // The probe slices the head. All other jobs match the runtime guard.
        if (n != 16384 && !mi50_gemv::eligible(jobs, nj, n, NC)) std::exit(4);
        if (!mi50_gemv::dispatch<NC>(jobs, nj, n, nullptr)) std::exit(4);
    } else if constexpr (M < 0)
        strata_ds4_launch(mv_kernel<kQ5_K, NC>, grid, kThreads, 0, nullptr, jobs);
    else
        strata_ds4_launch(mi50_gemv::q5<NC, NT, M, K>, grid, NT, 0, nullptr, jobs);
}

template<int K, int NC>
void test(const char* label, int n, int nj, int rounds, int launches, std::mt19937& rng) {
    constexpr int stride = K / 256 * 176;
    // The eight output slices are interleaved by activation. The two
    // shared gate/up jobs read the same input but have disjoint outputs.
    std::vector<uint8_t> weights((size_t) n * nj * stride);
    for (auto& v : weights) v = (uint8_t) rng();
    for (size_t i = 0; i < weights.size(); i += 176) {
        const uint16_t scale[2] = {(uint16_t) (0x0800u + rng() % 0x3000u),
                                   (uint16_t) (0x0800u + rng() % 0x3000u)};
        std::memcpy(&weights[i], scale, 4);
    }
    const int n_in = nj == 8 ? nj : 1;
    std::vector<int8_t> q((size_t) K * NC * n_in);
    std::vector<float> d(q.size() / 32);
    std::vector<int16_t> xs(q.size() / 16);
    for (auto& v : q) v = (int8_t) rng();
    for (auto& v : d) v = (1 + rng() % 1000) * 0.0000237f;
    for (size_t i = 0; i < xs.size(); ++i)
        xs[i] = std::accumulate(&q[16*i], &q[16*i] + 16, 0);
    uint8_t* w = upload(weights);
    int8_t* xq = upload(q);
    float* xd = upload(d);
    int16_t* sums = upload(xs);
    constexpr int pad = 32;
    const int outputs = nj * n * NC;
    std::vector<uint32_t> ref(outputs + 2 * pad, 0xffffffffu), got(ref.size());
    const size_t bytes = ref.size() * sizeof(uint32_t);
    float* y;
    check(hipMalloc(&y, bytes));
    Jobs jobs{};
    for (int j = 0; j < nj; ++j) {
        MvJob& a = jobs.j[j];
        const int base = nj == 8 ? j * NC * K : 0;
        a.type = kQ5_K;
        a.k = K; a.n = n; a.ncol = NC; a.ld = stride;
        a.w = w + (size_t) j * n * stride;
        a.xq = xq + base;
        a.xd = xd + base / 32;
        a.xs = sums + base / 16;
        a.y = y + pad + j * n * (nj == 8 ? 1 : NC);
        a.ycs = nj == 8 ? nj * n : n;
    }
#define V(t,m) { "row-" #t "-" #m, submit<NC, t, m>, {} }
#define F(t,m) { "fixed-" #t "-" #m, submit<NC, t, m, K>, {} }
    std::vector<Trial> cases = {
        {"reference", submit<NC, kThreads, -1>, {}},
        V(64,0), V(128,0), V(256,0), V(512,0),
        V(128,1), V(128,2), V(128,3), V(128,4), V(128,5), V(128,6), V(128,7),
        V(64,7), V(256,7), V(512,7), V(256,3),
        F(128,0), F(128,3), F(128,7),
        V(64,8), V(128,8), V(256,8), V(512,8),
        V(128,9), V(128,10), V(128,11), V(128,12), V(128,13), V(128,14), V(128,15),
        V(128,24), V(128,25), V(128,26), V(128,27), V(128,31),
        F(128,8), F(128,11), F(128,15), F(128,24), F(128,27), F(128,31),
    };
#undef F
#undef V
    for (auto& t : cases) {
        check(hipMemset(y, 0xff, bytes));
        t.run(jobs, nj, n);
        check(hipGetLastError());
        check(hipMemcpy(got.data(), y, bytes, hipMemcpyDeviceToHost));
        if (&t == &cases[0]) {
            for (size_t i = 0; i < got.size(); ++i) {
                bool bad = (i < pad || i >= pad + outputs) ? got[i] != 0xffffffffu : (got[i] & 0x7f800000u) == 0x7f800000u;
                if (bad) {
                    std::fprintf(stderr, "reference failed at %zu\n", i);
                    std::exit(2);
                }
            }
            ref = got;
        } else if (got != ref) {
            const size_t i = std::mismatch(got.begin(), got.end(), ref.begin()).first - got.begin();
            std::fprintf(stderr, "mismatch %s %s NC=%d i=%zu %08x vs %08x\n", label, t.mode, NC, i, ref[i], got[i]);
            std::exit(3);
        }
    }

    hipEvent_t start, stop;
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));
    std::vector<size_t> order(cases.size());
    std::iota(order.begin(), order.end(), 0);
    for (int r = -1; r < rounds; ++r) {
        std::shuffle(order.begin(), order.end(), rng);
        for (auto j : order) {
            Trial& t = cases[j];
            check(hipEventRecord(start));
            for (int i = 0; i < launches; ++i) t.run(jobs, nj, n);
            check(hipEventRecord(stop));
            check(hipEventSynchronize(stop));
            check(hipGetLastError());
            float ms = 0;
            check(hipEventElapsedTime(&ms, start, stop));
            if (r >= 0) t.times.push_back(ms * 1000 / launches);
        }
    }
    for (auto& t : cases) std::sort(t.times.begin(), t.times.end());
    const float ref_us = cases[0].times[rounds / 2];
    for (auto& t : cases) {
        const float us = t.times[rounds / 2];
        std::printf("%-10s %d %d %5d %4d %-14s %9.3f %9.3f %9.3f %+.2f%% exact=%d\n",
                    label, NC, nj, n, K, t.mode, us, t.times.front(), t.times.back(), 100*(us/ref_us-1), outputs);
    }
    std::fflush(stdout);
    check(hipEventDestroy(start)); check(hipEventDestroy(stop));
    check(hipFree(w)); check(hipFree(xq)); check(hipFree(xd)); check(hipFree(sums)); check(hipFree(y));
}

template<int NC>
void shapes(int rounds, int launches, std::mt19937& rng) {
    test<1280, NC>("wq_b", 32768, 1, rounds, launches, rng);
    test<4096, NC>("wo_a", 1024, 8, rounds, launches, rng);
    test<8192, NC>("wo_b", 5120, 1, rounds, launches, rng);
    test<5120, NC>("w1_w3", 2304, 2, rounds, launches, rng);
    test<2304, NC>("w2", 5120, 1, rounds, launches, rng);
    test<5120, NC>("head_slice", 16384, 1, rounds, launches, rng);
}
}

int main(int argc, char** argv) {
    const int device = argc > 1 ? std::atoi(argv[1]) : 0;
    const int rounds = argc > 2 ? std::atoi(argv[2]) : 7;
    const int calls = argc > 3 ? std::atoi(argv[3]) : 24;
    if (device < 0 || rounds < 1 || !(rounds & 1) || calls < 1 || argc > 4) return 2;
    check(hipSetDevice(device));
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, device));
    if (std::strncmp(prop.gcnArchName, "gfx906", 6) || (prop.gcnArchName[6] && prop.gcnArchName[6] != ':') ||
        prop.warpSize != 64) return 2;
    std::mt19937 rng(1214);
    std::printf("%s GPU%d, %d samples x %d calls, timing in us\n", prop.gcnArchName, device, rounds, calls);
    std::puts("matrix NC nj n k mode-threads-mask median min max delta");
    shapes<1>(rounds, calls, rng);
    shapes<2>(rounds, calls, rng);
}
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--emit", type=Path, required=True)
    ap.add_argument("--selected", action="store_true", help="compare only the selected dispatch to the reference")
    args = ap.parse_args()
    args.emit.write_text(source(args.root / "engine", args.selected), encoding="utf-8")
