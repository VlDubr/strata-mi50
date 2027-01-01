#!/usr/bin/env python3
"""Emit a standalone gfx906 HIP probe for the two-row route publication.

Compare three paths for T=2 (n=384, k=5, dim=5120):
  separate   route_publish_kernel<0> (two blocks) + publish_kernel
  fused512   route_publish_kernel<2> (one 512-thread block, 256 threads/row)
  fused1024  route_publish_kernel_1024<2> (one 1024-thread block, 512 threads/row)
and the production T=1 fused path (route_publish_kernel<1>, 512 threads).

The emitted file contains the production routing/dispatch code copied from
engine/src/dsv41_mi50/ds4_kernels.cu and ds4_kernels.cuh.  The wide kernel is
derived from route_publish_kernel by changing only the block bound and the
per-row thread count, so all system fences and the sequence publication order
stay unchanged.  It checks every mapped request field (x, ids, w, plan, T, na,
seq) and output parity across representative CPU/resident combinations before
median timing with fixed data.

--vector-sweep emits a second standalone probe that compares the production
separate and fused512 paths with safe variants derived from the same extracted
route_publish_kernel (same fences, guards and launch shape):
  v4       aligned float4 stores for req->x, scalar tail/fallback
  v2       aligned float2 stores for req->x, scalar tail/fallback
  lead     warp-leader parallel reduction for each winner, serial scan kept
  v4lead   v4 + lead
  v2lead   v2 + lead
It keeps bitwise parity and tail guards (including tie and NaN fallback checks)
and times matched deterministic resident-only, CPU-one-row and CPU-two-rows
cases with forced top picks at T=2, plus resident-only and CPU-one-row at T=1.

Usage:
  python3 tools/mi50_publish17.py --emit /tmp/publish17.cpp
  hipcc -O3 --offload-arch=gfx906 -std=c++17 /tmp/publish17.cpp -o /tmp/publish17
  /tmp/publish17 0

  python3 tools/mi50_publish17.py --vector-sweep --emit /tmp/publish17_sweep.cpp
  hipcc -O3 --offload-arch=gfx906 -std=c++17 /tmp/publish17_sweep.cpp -o /tmp/publish17_sweep
  /tmp/publish17_sweep 0
"""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "engine/src/dsv41_mi50"
COMPAT = ROOT / "engine/include/strata/hip_compat/intrinsics.hpp"


def one(text, needle):
    n = text.count(needle)
    if n != 1:
        raise SystemExit("emitter out of date: %r matches %d times" % (needle[:56], n))


def between(text, start, end):
    one(text, start)
    a = text.index(start)
    b = text.index(end, a) + len(end)
    return text[a:b]


def function(text, start):
    one(text, start)
    a = text.index(start)
    b = text.index("\n}", a) + 2
    return text[a:b]


def wide_kernel(old_kernel):
    old_head = "template<int InlineRows>\n__global__ void __launch_bounds__(512) route_publish_kernel("
    new_head = "template<int InlineRows>\n__global__ void __launch_bounds__(1024) route_publish_kernel_1024("
    old_nt = "constexpr int rows = InlineRows ? InlineRows : 1, nt = 512 / rows;"
    new_nt = "constexpr int rows = InlineRows ? InlineRows : 1, nt = 512;"
    if old_kernel.count(old_head) != 1 or old_kernel.count(old_nt) != 1:
        raise SystemExit("emitter out of date: route_publish_kernel layout changed")
    return old_kernel.replace(old_head, new_head).replace(old_nt, new_nt)


X_COPY_OLD = (
    "    if (req != nullptr && sm.on_cpu)\n"
    "        for (int i = tid; i < dim; i += nt) req->x[t][i] = x[(size_t) t * dim + i];"
)

LEADER_SCAN_OLD = (
    "        if (tid == 0) {\n"
    "            float b = -FLT_MAX;\n"
    "            int ix = 0x7fffffff;\n"
    "            for (int q = 0; q < nt / 32; ++q)\n"
    "                if (bv[q] > b || (bv[q] == b && bi[q] < ix)) b = bv[q], ix = bi[q];\n"
    "            if (ix >= n) ix = route_fallback_pick(pick, r, n);   // (a non-finite gate input: see route_fallback_pick)\n"
    "            pick[r] = ix;\n"
    "            bs[ix] = -FLT_MAX;\n"
    "        }"
)

# (printed name, kernel name, x vector width or None, leader reduction)
SWEEP_VARIANTS = (
    ("v4", "route_publish_kernel_v4", 4, False),
    ("v2", "route_publish_kernel_v2", 2, False),
    ("lead", "route_publish_kernel_lead", None, True),
    ("v4lead", "route_publish_kernel_v4lead", 4, True),
    ("v2lead", "route_publish_kernel_v2lead", 2, True),
)


def x_copy_variant(width):
    if width == 4:
        align_mask = 15
    elif width == 2:
        align_mask = 7
    else:
        raise SystemExit("unsupported vector width")
    return (
        "    if (req != nullptr && sm.on_cpu) {\n"
        "        const float* src = x + (size_t) t * dim;\n"
        "        float* dst = req->x[t];\n"
        "        const bool aligned = ((((uintptr_t) src) | ((uintptr_t) dst)) & %du) == 0;\n"
        "        const int nv = dim & ~%d;\n"
        "        if (aligned && nv > 0) {\n"
        "            const int nvec = nv / %d;\n"
        "            for (int i = tid; i < nvec; i += nt) ((float%d*) dst)[i] = ((const float%d*) src)[i];\n"
        "            for (int i = nv + tid; i < dim; i += nt) dst[i] = src[i];\n"
        "        } else {\n"
        "            for (int i = tid; i < dim; i += nt) dst[i] = src[i];\n"
        "        }\n"
        "    }"
    ) % (align_mask, width - 1, width, width, width)


def leader_scan_variant():
    return (
        "        if (tid < 32) {\n"
        "            float b = tid < nt / 32 ? bv[tid] : -FLT_MAX;\n"
        "            int ix = tid < nt / 32 ? bi[tid] : 0x7fffffff;\n"
        "            for (int o = 16; o > 0; o >>= 1) {\n"
        "                const float ob = __shfl_xor_sync(0xffffffffu, b, o);\n"
        "                const int oi = __shfl_xor_sync(0xffffffffu, ix, o);\n"
        "                if (ob > b || (ob == b && oi < ix)) b = ob, ix = oi;\n"
        "            }\n"
        "            if (tid == 0) {\n"
        "                if (ix >= n) ix = route_fallback_pick(pick, r, n);   // (a non-finite gate input: see route_fallback_pick)\n"
        "                pick[r] = ix;\n"
        "                bs[ix] = -FLT_MAX;\n"
        "            }\n"
        "        }"
    )


def variant_kernel(old_kernel, name, x_width, leader):
    old_head = "template<int InlineRows>\n__global__ void __launch_bounds__(512) route_publish_kernel("
    new_head = "template<int InlineRows>\n__global__ void __launch_bounds__(512) %s(" % name
    one(old_kernel, old_head)
    text = old_kernel.replace(old_head, new_head)
    if x_width is not None:
        one(text, X_COPY_OLD)
        text = text.replace(X_COPY_OLD, x_copy_variant(x_width))
    if leader:
        one(text, LEADER_SCAN_OLD)
        text = text.replace(LEADER_SCAN_OLD, leader_scan_variant())
    return text


def extract_parts():
    kernels = (SRC / "ds4_kernels.cu").read_text(encoding="utf-8")
    header = (SRC / "ds4_kernels.cuh").read_text(encoding="utf-8")
    launch = (SRC / "ds4_launch.h").read_text(encoding="utf-8")
    intrinsics = COMPAT.read_text(encoding="utf-8")

    constants = between(header, "constexpr int kWin = 16;", "constexpr int kPicks = 8;")
    request_consts = between(
        header,
        "constexpr int kRing = 256;",
        "constexpr int kAhead1 = 16, kAhead = kAhead1 + kPicks;",
    )
    req = between(header, "struct Req {", "\n};")
    launch_fn = between(
        launch,
        "template <class... KA, class... CA>",
        "#define strata_ds4_launch(...) strata_ds4_launch_at(__FILE__, __LINE__, __VA_ARGS__)",
    )

    fallback_prefix = "#if !defined(STRATA_METAL)\n__device__ int g_router_bad"
    one(kernels, fallback_prefix)
    fallback_start = kernels.index(fallback_prefix)
    fallback_marker = "__device__ __forceinline__ int route_fallback_pick"
    one(kernels, fallback_marker)
    fallback_fn = kernels.index(fallback_marker, fallback_start)
    fallback_end = kernels.index("\n}", fallback_fn) + 2
    fallback = kernels[fallback_start:fallback_end]
    publish_request = function(kernels, "__device__ __forceinline__ void publish_request")
    old_kernel = function(
        kernels,
        "template<int InlineRows>\n__global__ void __launch_bounds__(512) route_publish_kernel(",
    )
    publish_kernel = function(kernels, "__global__ void publish_kernel(")
    one(kernels, "constexpr int kSigVals = 9;")
    sig_start = kernels.index("constexpr int kSigVals = 9;")
    sig_marker = "__global__ void __launch_bounds__(1024) route_publish_sig_kernel("
    one(kernels, sig_marker)
    sig_fn_start = kernels.index(sig_marker, sig_start)
    sig_end = kernels.index("\n}", sig_fn_start) + 2
    sig_kernel = kernels[sig_start:sig_end]
    route_publish = function(kernels, "void route_publish(const float* logits")

    shim = (
        "namespace strata::hip_compat {\n"
        + function(intrinsics, "__device__ __forceinline__ void require_full_wave_mask")
        + "\n\n"
        + function(
            intrinsics,
            "template <typename T>\n__device__ __forceinline__ T shfl_xor_sync",
        )
        + "\n\n"
        + function(intrinsics, "template <typename T>\n__device__ __forceinline__ T shfl_sync")
        + "\n}\n"
        + "#define __shfl_xor_sync(...) (::strata::hip_compat::shfl_xor_sync(__VA_ARGS__))\n"
        + "#define __shfl_sync(...) (::strata::hip_compat::shfl_sync(__VA_ARGS__))\n\n"
    )

    return {
        "shim": shim,
        "constants": constants,
        "request_consts": request_consts,
        "req": req,
        "launch_fn": launch_fn,
        "fallback": fallback,
        "publish_request": publish_request,
        "old_kernel": old_kernel,
        "publish_kernel": publish_kernel,
        "sig_kernel": sig_kernel,
        "route_publish": route_publish,
    }


def source():
    p = extract_parts()
    return (
        PREAMBLE
        + p["shim"]
        + p["constants"]
        + "\n"
        + p["request_consts"]
        + "\n"
        + p["req"]
        + "\n\n"
        + p["launch_fn"]
        + "\n\n"
        + p["fallback"]
        + "\n\n"
        + p["publish_request"]
        + "\n\n"
        + p["old_kernel"]
        + "\n\n"
        + wide_kernel(p["old_kernel"])
        + "\n\n"
        + p["publish_kernel"]
        + "\n\n"
        + p["sig_kernel"]
        + "\n\n"
        + p["route_publish"]
        + "\n\n"
        + WIDE_DISPATCH
        + PROBE
    )


def sweep_source():
    p = extract_parts()
    variants = "\n\n".join(
        variant_kernel(p["old_kernel"], kernel_name, x_width, leader)
        for _, kernel_name, x_width, leader in SWEEP_VARIANTS
    )
    return (
        PREAMBLE
        + p["shim"]
        + p["constants"]
        + "\n"
        + p["request_consts"]
        + "\n"
        + p["req"]
        + "\n\n"
        + p["launch_fn"]
        + "\n\n"
        + p["fallback"]
        + "\n\n"
        + p["publish_request"]
        + "\n\n"
        + p["old_kernel"]
        + "\n\n"
        + variants
        + "\n\n"
        + p["publish_kernel"]
        + "\n\n"
        + p["sig_kernel"]
        + "\n\n"
        + p["route_publish"]
        + "\n\n"
        + SWEEP_DISPATCH
        + SWEEP_PROBE
    )


PREAMBLE = r"""// Standalone gfx906 probe for T=2 route publication (generated by tools/mi50_publish17.py).
#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using cudaStream_t = hipStream_t;
using cudaError_t = hipError_t;
static inline cudaError_t cudaGetLastError() { return hipGetLastError(); }
static inline const char* cudaGetErrorString(cudaError_t e) { return hipGetErrorString(e); }
constexpr cudaError_t cudaSuccess = hipSuccess;

#define STRATA_USE_HIP 1
#define STRATA_EXPERIMENTAL_GFX906 1

"""

WIDE_DISPATCH = r"""// Probe-only dispatch for the new wide kernel: the same guard and launch
// arguments as route_publish's gfx906 fused branch, with T == 2 and 1024 threads.
void route_publish_wide(const float* logits, const float* bias, int n, int k, int T, float route_scale,
                        const unsigned long long* vram, const float* x, int dim, int* idx, float* w,
                        unsigned long long* plan_ptr, Req* req, unsigned seq, cudaStream_t s,
                        const float* bias_vl, unsigned vl, int na0, int na1, int sigmoid,
                        const float* bias_bos, unsigned bos) {
    if (!(req != nullptr && seq != 0u && !sigmoid && n == 384 && k > 0 && k <= kPicks && T == 2)) std::abort();
    const auto kernel = route_publish_kernel_1024<2>;
    strata_ds4_launch(kernel, 1, 1024, 0, s, logits, bias, n, k, route_scale, vram, x, dim, idx, w, plan_ptr, req,
                      vl != 0 ? bias_vl : nullptr, vl, sigmoid, bos != 0 ? bias_bos : nullptr, bos, seq, na0, na1);
}
"""

PROBE = r"""
static void check(hipError_t err) {
    if (err == hipSuccess) return;
    std::fprintf(stderr, "%s\n", hipGetErrorString(err));
    std::exit(1);
}

constexpr int kDim = 5120, kExperts = 384, kTop = 5;

struct Data {
    float x[2*5120], logits[2048], bias[384], alternate[384];
    unsigned long long resident[384];
};

struct Output {
    float w[2*kPicks];
    int idx[2*kPicks];
    unsigned long long plan[2*kPicks];
};

static void set_resident(Data& d, int cpu) {
    for (int i = 0; i < kExperts; ++i)
        d.resident[i] = cpu == 2 || (cpu == 1 && i % 4 == 0) ? 0ull : 0x10000ull + 256u * (unsigned) i;
}

int main(int argc, char** argv) {
    if (argc > 2) return 2;
    const int device = argc == 2 ? std::atoi(argv[1]) : 0;
    check(hipSetDevice(device));
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, device));
    if (std::strncmp(prop.gcnArchName, "gfx906", 6) ||
        (prop.gcnArchName[6] && prop.gcnArchName[6] != ':')) return 2;
    std::printf("GPU%d %s\n", device, prop.gcnArchName);

    Req* mail;
    Req* mapped;
    check(hipHostMalloc((void**) &mail, sizeof(Req), hipHostMallocMapped | hipHostMallocPortable));
    check(hipHostGetDevicePointer((void**) &mapped, mail, 0));
    Data* in;
    Output* out;
    check(hipMalloc((void**) &in, sizeof(Data)));
    check(hipMalloc((void**) &out, sizeof(Output)));
    hipStream_t stream;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    hipEvent_t start, stop;
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));

    static Req expected;
    unsigned seq = 0;
    Data host;
    std::mt19937 rng(1214);
    auto next = [&] { return (int(rng() % 10000) - 5000) * .001f; };
    auto launch = [&](int mode, int rows, unsigned id) {
        if (mode == 2) {
            route_publish_wide(in->logits, in->bias, kExperts, kTop, rows, 1.25f, in->resident, in->x, kDim,
                               out->idx, out->w, out->plan, mapped, id, stream, in->alternate, 2, 0, 0,
                               0, in->alternate, 1);
        } else {
            route_publish(in->logits, in->bias, kExperts, kTop, rows, 1.25f, in->resident, in->x, kDim,
                          out->idx, out->w, out->plan, mapped, id, stream, in->alternate, 2, 0, 0,
                          0, in->alternate, 1, mode == 1);
        }
    };

    for (int rows : {2, 1}) {
        const int modes = rows == 2 ? 3 : 2;
        for (int cpu : {0, 1, 2}) {
            bool saw_cpu = false, saw_resident = false, saw_split_row = false;
            for (int trial = 0; trial < 64; ++trial) {
                for (float& v : host.x) v = next();
                for (float& v : host.logits) v = trial ? next() : 0;
                for (float& v : host.bias) v = trial ? next() : 0;
                for (float& v : host.alternate) v = trial ? next() : 0;
                set_resident(host, cpu);
                if (trial == 1 && cpu == 1) {
                    // Row 0 picks a CPU expert (4), row 1 stays on resident experts.
                    for (float& v : host.logits) v = 0;
                    for (float& v : host.bias) v = 0;
                    for (float& v : host.alternate) v = 0;
                    if (rows == 2) host.logits[0*1024 + 4] = 100.0f;
                    const int row = rows == 2 ? 1 : 0;
                    host.logits[row*1024 + 1] = 100.0f;
                    host.logits[row*1024 + 2] = 99.0f;
                    host.logits[row*1024 + 3] = 98.0f;
                    host.logits[row*1024 + 5] = 97.0f;
                    host.logits[row*1024 + 6] = 96.0f;
                }
                check(hipMemcpy(in, &host, sizeof(host), hipMemcpyHostToDevice));
                Output values[3];
                for (int mode = 0; mode < modes; ++mode) {
                    std::memset(mail, 0x5a, sizeof(Req));
                    check(hipMemsetAsync(out, 0x5a, sizeof(Output), stream));
                    launch(mode, rows, ++seq);
                    check(hipGetLastError());
                    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                    while (*(volatile unsigned*) &mail->seq != seq)
                        if (std::chrono::steady_clock::now() > until) return 3;
                    std::atomic_thread_fence(std::memory_order_acquire);
                    if (mail->T != rows || mail->na[0] || mail->na[1]) return 4;
                    if (mode) {
                        expected.seq = seq;
                        if (std::memcmp(mail, &expected, sizeof(Req))) return 5;
                    }
                    check(hipStreamSynchronize(stream));
                    if (!mode) std::memcpy(&expected, mail, sizeof(Req));
                    check(hipMemcpy(&values[mode], out, sizeof(Output), hipMemcpyDeviceToHost));
                    bool row0_cpu = false, row1_cpu = false;
                    for (int t = 0; t < rows; ++t) {
                        bool transfer = false;
                        for (int i = 0; i < kTop; ++i) {
                            const int id = mail->ids[t][i];
                            if (id < 0 || id >= kExperts ||
                                values[mode].idx[t*kPicks + i] != id ||
                                values[mode].w[t*kPicks + i] != mail->w[t][i] ||
                                values[mode].plan[t*kPicks + i] != host.resident[id]) return 6;
                            transfer |= host.resident[id] == 0ull;
                        }
                        if (t == 0) row0_cpu = transfer;
                        if (t == 1) row1_cpu = transfer;
                        saw_cpu |= transfer;
                        saw_resident |= !transfer;
                        if (transfer) {
                            if (std::memcmp(&host.x[t*kDim], mail->x[t], kDim * sizeof(float))) return 7;
                        } else {
                            const unsigned char* xb = (const unsigned char*) mail->x[t];
                            for (int i = 0; i < kDim * 4; ++i)
                                if (xb[i] != 0x5a) return 9;
                        }
                    }
                    if (trial == 1 && cpu == 1 && rows == 2) {
                        if (!(row0_cpu && !row1_cpu)) return 9;
                        saw_split_row = true;
                    }
                }
                for (int mode = 1; mode < modes; ++mode)
                    if (std::memcmp(&values[0], &values[mode], sizeof(Output))) return 8;
            }
            if (cpu == 0 && !saw_resident) return 10;
            if (cpu == 2 && !saw_cpu) return 10;
            if (cpu == 1 && !(saw_cpu && saw_resident)) return 10;
            if (rows == 2 && cpu == 1 && !saw_split_row) return 10;
            std::printf("rows=%d cpu=%d parity=64 ok\n", rows, cpu);
        }
    }

    // Timing uses one fixed data set and resident table per (rows, cpu) pair.
    Data timing;
    for (float& v : timing.x) v = next();
    for (float& v : timing.logits) v = next();
    for (float& v : timing.bias) v = next();
    for (float& v : timing.alternate) v = next();
    for (float& v : timing.x) if (!std::isfinite(v)) return 11;
    const int rounds = 11, launches = 128;
    for (int rows : {2, 1}) {
        const int modes = rows == 2 ? 3 : 2;
        for (int cpu : {0, 1, 2}) {
            set_resident(timing, cpu);
            check(hipMemcpy(in, &timing, sizeof(timing), hipMemcpyHostToDevice));
            check(hipStreamSynchronize(stream));
            std::vector<float> times[3];
            for (int r = 0; r < rounds; ++r) {
                for (int k = 0; k < modes; ++k) {
                    const int mode = (k + r) % modes;
                    check(hipEventRecord(start, stream));
                    for (int i = 0; i < launches; ++i) launch(mode, rows, ++seq);
                    check(hipEventRecord(stop, stream));
                    check(hipEventSynchronize(stop));
                    float ms = 0;
                    check(hipEventElapsedTime(&ms, start, stop));
                    times[mode].push_back(ms * 1000.0f / launches);
                }
            }
            for (int mode = 0; mode < modes; ++mode) std::sort(times[mode].begin(), times[mode].end());
            if (rows == 2)
                std::printf("rows=2 cpu=%d separate=%.3f fused512=%.3f fused1024=%.3f us\n",
                            cpu, times[0][rounds/2], times[1][rounds/2], times[2][rounds/2]);
            else
                std::printf("rows=1 cpu=%d separate=%.3f fused512=%.3f us\n",
                            cpu, times[0][rounds/2], times[1][rounds/2]);
        }
    }

    check(hipEventDestroy(start));
    check(hipEventDestroy(stop));
    check(hipStreamDestroy(stream));
    check(hipFree(in));
    check(hipFree(out));
    check(hipHostFree(mail));
    return 0;
}
"""


SWEEP_DISPATCH = r"""// Probe-only dispatch for the publication variants.  Every variant keeps
// route_publish's fused gfx906 guard, the 1x512 launch shape, the same system
// fences and sequence publication order; only the x copy and/or the winner
// reduction differ from the extracted production route_publish_kernel.
template<int InlineRows>
void route_publish_variant(const float* logits, const float* bias, int n, int k, float route_scale,
                           const unsigned long long* vram, const float* x, int dim, int* idx, float* w,
                           unsigned long long* plan_ptr, Req* req, unsigned seq, cudaStream_t s,
                           const float* bias_vl, unsigned vl, int na0, int na1, int sigmoid,
                           const float* bias_bos, unsigned bos, int variant) {
    if (!(req != nullptr && seq != 0u && !sigmoid && n == 384 && k > 0 && k <= kPicks && InlineRows >= 1 && InlineRows <= 2))
        std::abort();
    const float* bvl = vl != 0 ? bias_vl : nullptr;
    const float* bbos = bos != 0 ? bias_bos : nullptr;
    switch (variant) {
    case 0: {
        const auto kernel = route_publish_kernel_v4<InlineRows>;
        strata_ds4_launch(kernel, 1, 512, 0, s, logits, bias, n, k, route_scale, vram, x, dim, idx, w, plan_ptr, req,
                          bvl, vl, sigmoid, bbos, bos, seq, na0, na1);
        break;
    }
    case 1: {
        const auto kernel = route_publish_kernel_v2<InlineRows>;
        strata_ds4_launch(kernel, 1, 512, 0, s, logits, bias, n, k, route_scale, vram, x, dim, idx, w, plan_ptr, req,
                          bvl, vl, sigmoid, bbos, bos, seq, na0, na1);
        break;
    }
    case 2: {
        const auto kernel = route_publish_kernel_lead<InlineRows>;
        strata_ds4_launch(kernel, 1, 512, 0, s, logits, bias, n, k, route_scale, vram, x, dim, idx, w, plan_ptr, req,
                          bvl, vl, sigmoid, bbos, bos, seq, na0, na1);
        break;
    }
    case 3: {
        const auto kernel = route_publish_kernel_v4lead<InlineRows>;
        strata_ds4_launch(kernel, 1, 512, 0, s, logits, bias, n, k, route_scale, vram, x, dim, idx, w, plan_ptr, req,
                          bvl, vl, sigmoid, bbos, bos, seq, na0, na1);
        break;
    }
    case 4: {
        const auto kernel = route_publish_kernel_v2lead<InlineRows>;
        strata_ds4_launch(kernel, 1, 512, 0, s, logits, bias, n, k, route_scale, vram, x, dim, idx, w, plan_ptr, req,
                          bvl, vl, sigmoid, bbos, bos, seq, na0, na1);
        break;
    }
    default:
        std::abort();
    }
}
"""

SWEEP_PROBE = r"""
static void check(hipError_t err) {
    if (err == hipSuccess) return;
    std::fprintf(stderr, "%s\n", hipGetErrorString(err));
    std::exit(1);
}

constexpr int kDim = 5120, kExperts = 384, kTop = 5;
constexpr int kModes = 7;
static const char* const kModeNames[kModes] = {"separate", "fused512", "v4", "v2", "lead", "v4lead", "v2lead"};
constexpr int kNa0 = 2, kNa1 = 1;

struct Data {
    float x[2*5120], logits[2048], bias[384], alternate[384];
    unsigned long long resident[384];
};

struct Output {
    float w[2*kPicks];
    int idx[2*kPicks];
    unsigned long long plan[2*kPicks];
};

static Req* g_mail;
static Req* g_mapped;
static Data* g_in;
static Output* g_out;
static hipStream_t g_stream;
static unsigned g_seq;
static Req g_ref_req;
static Output g_values[kModes];

static unsigned bits(float v) {
    unsigned u;
    std::memcpy(&u, &v, sizeof u);
    return u;
}

static void launch_mode(int mode, int rows, int k, unsigned id, int dim) {
    if (mode <= 1) {
        route_publish(g_in->logits, g_in->bias, kExperts, k, rows, 1.25f, g_in->resident, g_in->x, dim,
                      g_out->idx, g_out->w, g_out->plan, g_mapped, id, g_stream, g_in->alternate, 2,
                      kNa0, kNa1, 0, g_in->alternate, 1, mode == 1);
    } else if (rows == 2) {
        route_publish_variant<2>(g_in->logits, g_in->bias, kExperts, k, 1.25f, g_in->resident, g_in->x, dim,
                                 g_out->idx, g_out->w, g_out->plan, g_mapped, id, g_stream, g_in->alternate, 2,
                                 kNa0, kNa1, 0, g_in->alternate, 1, mode - 2);
    } else {
        route_publish_variant<1>(g_in->logits, g_in->bias, kExperts, k, 1.25f, g_in->resident, g_in->x, dim,
                                 g_out->idx, g_out->w, g_out->plan, g_mapped, id, g_stream, g_in->alternate, 2,
                                 kNa0, kNa1, 0, g_in->alternate, 1, mode - 2);
    }
}

static void fill_x(Data& d) {
    for (int i = 0; i < 2 * kDim; ++i) d.x[i] = (float) ((i * 37) % 251) * 0.125f - 3.0f;
}

static void forced_data(Data& d, int rows, int cpu_rows) {
    std::memset(&d, 0, sizeof d);
    fill_x(d);
    for (int i = 0; i < kExperts; ++i) d.resident[i] = 0x10000ull + 256ull * (unsigned) i;
    for (int t = 0; t < rows; ++t)
        for (int i = 0; i < kTop; ++i) d.logits[t * 1024 + t * 5 + i] = 100.0f - 10.0f * i;
    if (cpu_rows >= 1) d.resident[0] = 0ull;
    if (rows == 2 && cpu_rows >= 2) d.resident[5] = 0ull;
}

static int run_case(const Data& host, int rows, int k, int dim, const int* expect_ids, int expect_cpu_mask,
                    int expect_bad) {
    check(hipMemcpy(g_in, &host, sizeof(host), hipMemcpyHostToDevice));
    int bad[kModes] = {};
    // seq is part of the mailbox bytes. Reset the sentinel on every
    // launch, but compare the same request across all implementations.
    const unsigned seq = ++g_seq;
    for (int mode = 0; mode < kModes; ++mode) {
        std::memset(g_mail, 0x5a, sizeof(Req));
        check(hipMemsetAsync(g_out, 0x5a, sizeof(Output), g_stream));
        const int zero = 0;
        check(hipMemcpyToSymbol(g_router_bad, &zero, sizeof zero));
        launch_mode(mode, rows, k, seq, dim);
        check(hipGetLastError());
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (*(volatile unsigned*) &g_mail->seq != seq)
            if (std::chrono::steady_clock::now() > until) return 3;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (g_mail->T != rows || g_mail->na[0] != kNa0 || g_mail->na[1] != kNa1) return 4;
        check(hipStreamSynchronize(g_stream));
        int badv = 0;
        check(hipMemcpyFromSymbol(&badv, g_router_bad, sizeof badv));
        bad[mode] = badv;
        check(hipMemcpy(&g_values[mode], g_out, sizeof(Output), hipMemcpyDeviceToHost));
        if (mode == 0) std::memcpy(&g_ref_req, g_mail, sizeof(Req));
        else if (std::memcmp(g_mail, &g_ref_req, sizeof(Req))) return 8;
        int cpu_mask = 0;
        for (int t = 0; t < rows; ++t) {
            bool transfer = false;
            for (int i = 0; i < k; ++i) {
                const int id = g_mail->ids[t][i];
                if (id < 0 || id >= kExperts) return 6;
                if (expect_ids != nullptr && id != expect_ids[t * kPicks + i]) return 13;
                if (g_values[mode].idx[t * kPicks + i] != id) return 6;
                if (bits(g_values[mode].w[t * kPicks + i]) != bits(g_mail->w[t][i])) return 6;
                if (g_values[mode].plan[t * kPicks + i] != host.resident[id]) return 6;
                transfer |= host.resident[id] == 0ull;
            }
            if (transfer) {
                if (std::memcmp(host.x + t * dim, g_mail->x[t], (size_t) dim * sizeof(float))) return 7;
                const unsigned char* tail = (const unsigned char*) g_mail->x[t] + (size_t) dim * sizeof(float);
                for (int b = 0; b < (kMaxDim - dim) * 4; ++b)
                    if (tail[b] != 0x5a) return 14;
                cpu_mask |= 1 << t;
            } else {
                const unsigned char* xb = (const unsigned char*) g_mail->x[t];
                for (int b = 0; b < kMaxDim * 4; ++b)
                    if (xb[b] != 0x5a) return 9;
            }
        }
        for (int t = rows; t < 2; ++t) {
            const unsigned char* xb = (const unsigned char*) g_mail->x[t];
            for (int b = 0; b < kMaxDim * 4; ++b)
                if (xb[b] != 0x5a) return 9;
        }
        if (expect_cpu_mask >= 0 && cpu_mask != expect_cpu_mask) return 9;
        if (mode > 0) {
            if (std::memcmp(&g_values[0], &g_values[mode], sizeof(Output))) return 8;
            if (bad[mode] != bad[0]) return 15;
        }
    }
    if (expect_bad >= 0 && bad[0] != expect_bad) return 16;
    return 0;
}

static int report(int rc, const char* label) {
    if (rc) std::fprintf(stderr, "parity failed: %s rc=%d\n", label, rc);
    return rc;
}

int main(int argc, char** argv) {
    if (argc > 2) return 2;
    const int device = argc == 2 ? std::atoi(argv[1]) : 0;
    check(hipSetDevice(device));
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, device));
    if (std::strncmp(prop.gcnArchName, "gfx906", 6) || (prop.gcnArchName[6] && prop.gcnArchName[6] != ':')) return 2;
    std::printf("GPU%d %s\n", device, prop.gcnArchName);
    static_assert(offsetof(Req, x) % 16 == 0, "Req::x must stay 16-byte aligned for float4 stores");
    static_assert(sizeof(((Req*) 0)->x[0]) % 16 == 0, "Req::x rows must stay 16-byte aligned");

    check(hipHostMalloc((void**) &g_mail, sizeof(Req), hipHostMallocMapped | hipHostMallocPortable));
    check(hipHostGetDevicePointer((void**) &g_mapped, g_mail, 0));
    if ((((uintptr_t) g_mail) & 15u) != 0 || (((uintptr_t) g_mapped) & 15u) != 0) {
        std::fprintf(stderr, "mapped Req is not 16-byte aligned\n");
        return 12;
    }
    check(hipMalloc((void**) &g_in, sizeof(Data)));
    check(hipMalloc((void**) &g_out, sizeof(Output)));
    if ((((uintptr_t) g_in) & 15u) != 0) return 12;
    check(hipStreamCreateWithFlags(&g_stream, hipStreamNonBlocking));
    hipEvent_t start, stop;
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));

    Data host;
    std::mt19937 rng(1214);
    auto next = [&] { return (int(rng() % 10000) - 5000) * .001f; };
    for (int rows : {2, 1}) {
        for (int trial = 0; trial < 32; ++trial) {
            for (float& v : host.x) v = next();
            for (float& v : host.logits) v = next();
            for (float& v : host.bias) v = next();
            for (float& v : host.alternate) v = next();
            const int pattern = trial % 3;
            for (int i = 0; i < kExperts; ++i)
                host.resident[i] = pattern == 0 ? 0x10000ull + 256ull * (unsigned) i
                                   : pattern == 1 ? ((i % 4 == 0) ? 0ull : 0x10000ull + 256ull * (unsigned) i)
                                                  : 0ull;
            const int k = trial % 7 == 6 ? 8 : trial % 5 == 4 ? 1 : 5;
            const int rc = run_case(host, rows, k, kDim, nullptr, -1, 0);
            if (rc) return report(rc, "random");
        }
        std::printf("T=%d parity random=32 ok\n", rows);

        for (int cpu_rows = 0; cpu_rows <= (rows == 2 ? 2 : 1); ++cpu_rows) {
            forced_data(host, rows, cpu_rows);
            int expect_ids[2 * kPicks] = {};
            for (int t = 0; t < rows; ++t)
                for (int i = 0; i < kTop; ++i) expect_ids[t * kPicks + i] = t * 5 + i;
            const int mask = (cpu_rows >= 1 ? 1 : 0) | (rows == 2 && cpu_rows >= 2 ? 2 : 0);
            const int rc = run_case(host, rows, 5, kDim, expect_ids, mask, 0);
            if (rc) return report(rc, "forced");
        }
        std::printf("T=%d parity forced=resident/cpu1/cpu2 ok\n", rows);

        forced_data(host, rows, rows == 2 ? 2 : 1);
        {
            const int k = 1;
            int expect_ids[2 * kPicks] = {};
            for (int t = 0; t < rows; ++t) expect_ids[t * kPicks] = t * 5;
            const int rc = run_case(host, rows, k, kDim, expect_ids, rows == 2 ? 3 : 1, 0);
            if (rc) return report(rc, "forced k=1");
        }

        std::memset(&host, 0, sizeof host);
        fill_x(host);
        for (int i = 0; i < kExperts; ++i) host.resident[i] = 0x10000ull + 256ull * (unsigned) i;
        {
            int expect_ids[2 * kPicks] = {};
            for (int t = 0; t < rows; ++t)
                for (int i = 0; i < kTop; ++i) expect_ids[t * kPicks + i] = i;
            const int rc = run_case(host, rows, 5, kDim, expect_ids, 0, 0);
            if (rc) return report(rc, "ties");
        }

        std::memset(&host, 0, sizeof host);
        fill_x(host);
        for (int i = 0; i < kExperts; ++i) host.resident[i] = 0x10000ull + 256ull * (unsigned) i;
        host.resident[0] = 0ull;
        for (float& v : host.logits) v = NAN;
        {
            const int rc = run_case(host, rows, 5, kDim, nullptr, rows == 2 ? 3 : 1, 1);
            if (rc) return report(rc, "nan-all");
        }

        std::memset(&host, 0, sizeof host);
        fill_x(host);
        for (int i = 0; i < kExperts; ++i) host.resident[i] = 0x10000ull + 256ull * (unsigned) i;
        host.resident[1] = 0ull;
        for (int i = 0; i < 1024; i += 3) {
            host.logits[i] = NAN;
            host.logits[1024 + i] = NAN;
        }
        {
            const int pick5[5] = {1, 2, 4, 5, 7};
            int expect_ids[2 * kPicks] = {};
            for (int t = 0; t < rows; ++t)
                for (int i = 0; i < 5; ++i) expect_ids[t * kPicks + i] = pick5[i];
            const int rc = run_case(host, rows, 5, kDim, expect_ids, rows == 2 ? 3 : 1, 0);
            if (rc) return report(rc, "nan-mixed-ties");
        }

        for (int dim : {5119, 5118}) {
            forced_data(host, rows, rows == 2 ? 2 : 1);
            int expect_ids[2 * kPicks] = {};
            for (int t = 0; t < rows; ++t)
                for (int i = 0; i < kTop; ++i) expect_ids[t * kPicks + i] = t * 5 + i;
            const int rc = run_case(host, rows, 5, dim, expect_ids, rows == 2 ? 3 : 1, 0);
            if (rc) return report(rc, "odd-dim");
        }
        std::printf("T=%d parity k=1 ties nan-all nan-mixed-ties dim=5119/5118 ok\n", rows);
    }

    struct TimingScenario {
        const char* name;
        int cpu_rows;
    };
    static const TimingScenario scenarios2[] = {{"resident-only", 0}, {"cpu-1row", 1}, {"cpu-2rows", 2}};
    static const TimingScenario scenarios1[] = {{"resident-only", 0}, {"cpu-1row", 1}};
    static Data timing;
    const int rounds = 11, launches = 128;
    for (int rows : {2, 1}) {
        const TimingScenario* list = rows == 2 ? scenarios2 : scenarios1;
        const int nsc = rows == 2 ? 3 : 2;
        for (int sc = 0; sc < nsc; ++sc) {
            forced_data(timing, rows, list[sc].cpu_rows);
            check(hipMemcpy(g_in, &timing, sizeof(timing), hipMemcpyHostToDevice));
            check(hipStreamSynchronize(g_stream));
            std::vector<float> times[kModes];
            for (int r = 0; r < rounds; ++r) {
                for (int k = 0; k < kModes; ++k) {
                    const int mode = (k + r) % kModes;
                    check(hipEventRecord(start, g_stream));
                    for (int i = 0; i < launches; ++i) launch_mode(mode, rows, kTop, ++g_seq, kDim);
                    check(hipEventRecord(stop, g_stream));
                    check(hipEventSynchronize(stop));
                    float ms = 0;
                    check(hipEventElapsedTime(&ms, start, stop));
                    times[mode].push_back(ms * 1000.0f / launches);
                }
            }
            for (int mode = 0; mode < kModes; ++mode) std::sort(times[mode].begin(), times[mode].end());
            std::printf("T=%d scenario=%s separate=%.3f fused512=%.3f v4=%.3f v2=%.3f lead=%.3f v4lead=%.3f v2lead=%.3f us\n",
                        rows, list[sc].name, times[0][rounds/2], times[1][rounds/2], times[2][rounds/2],
                        times[3][rounds/2], times[4][rounds/2], times[5][rounds/2], times[6][rounds/2]);
        }
    }

    check(hipEventDestroy(start));
    check(hipEventDestroy(stop));
    check(hipStreamDestroy(g_stream));
    check(hipFree(g_in));
    check(hipFree(g_out));
    check(hipHostFree(g_mail));
    return 0;
}
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emit", type=Path, required=True, help="write the standalone .cpp source")
    ap.add_argument("--vector-sweep", action="store_true", help="emit the publication variant sweep probe")
    opt = ap.parse_args(argv)
    opt.emit.write_text(sweep_source() if opt.vector_sweep else source(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
