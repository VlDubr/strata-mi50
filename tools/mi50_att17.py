#!/usr/bin/env python3
"""Emit a standalone HIP parity + timed microbenchmark for MI50 sparse prompt attention (att14 vs att17).

Usage:
  python3 tools/mi50_att17.py --emit build/att17.cu
  python3 tools/mi50_att17.py --emit build/att17.cu --large --sweep
  python3 tools/mi50_att17.py --emit build/att17next.cu --next
  python3 tools/mi50_att17.py --emit build/att17planes.cu --planes
  hipcc -O3 -std=c++17 --offload-arch=gfx906 -x hip \\
      -DSTRATA_USE_HIP=1 -DSTRATA_EXPERIMENTAL_GFX906=1 \\
      -Iengine/include/strata/hip_compat -Iengine/include \\
      -Iengine/src/dsv41_mi50 -Iengine/third_party/ggml \\
      build/att17.cu -o build/att17
  HSA_FORCE_FINE_GRAIN_PCIE=1 build/att17 0

Host validation (no GPU required):
  python3 tools/mi50_att17.py --host-test
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "engine/src/dsv41_mi50"


def part(text, start, end):
    a = text.index(start)
    return text[a:text.index(end, a)]


def function_body(text, start):
    a = text.index(start)
    return text[a:text.index("\n}", a) + 2] + "\n"


def source(large=False, sweep=False, next_mode=False, planes=False):
    if planes:
        next_mode = True
    if next_mode:
        large = True
    kernels = (SRC / "ds4_kernels.cu").read_text(encoding="utf-8")
    header = (SRC / "ds4_kernels.cuh").read_text(encoding="utf-8")
    numbers = (SRC / "ds4_numerics.cuh").read_text(encoding="utf-8")
    att17 = (SRC / "ds4_att17.cuh").read_text(encoding="utf-8").replace("#pragma once\n", "")

    return (
        HEAD
        + part((SRC / "ds4_launch.h").read_text(encoding="utf-8"), "template <class... KA", "// (the Metal")
        + part(header, "struct AttnScratch {", "void sparse_attn(")
        + part(header, "constexpr int kKvBf16 =", "/// h[t][s][e]")
        + part(numbers, "__device__ __forceinline__ float e4m3_value", "/// v rounded")
        + part(kernels, "__device__ __forceinline__ float e2m1_val14", "// a UE8M0 scale")
        + part(kernels, "__device__ __forceinline__ float bf16f", "__device__ __forceinline__ uint16_t f2bf16")
        + part(kernels, "__device__ __forceinline__ float warp_sum", "// block-wide sum")
        + part(kernels, "template<int Offset, bool Fast>", "// a warp a token: lane j")
        + part(kernels, "constexpr int kAttTile =", "// --------")
        + part(kernels, "constexpr int kStage = 16;", "// unpack_sel_kernel over")
        + part(kernels, "template <int G>\n__global__ void __launch_bounds__(kThreads) sparse_attn_packed_kernel",
               "// DS4_FAST_ATTN=1:")
        + (SRC / "ds4_att13.inc").read_text(encoding="utf-8")
        + (SRC / "ds4_att14.inc").read_text(encoding="utf-8")
        + att17
        + part(kernels, "// the multiprocessors of the current device", "// DS4_ATTN_PRE:")
        + part(kernels, "static void mi50_prompt_attn_launch(", "\n#endif")
        + "\n"
        + part(kernels, "static void mi50_prompt_attn17_launch(", "\n#endif")
        + f"\n#define CHECK_NEXT {int(next_mode)}\n#define CHECK_PLANES {int(planes)}"
        + f"\n#define LARGE_SLAB {1 if large else 0}\n#define SWEEP_VARIANTS {1 if sweep else 0}\n"
        + RUN
    )


HEAD = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>
constexpr int kWin = 16, kThreads = 256;
int cdiv(int x, int y) { return (x + y - 1) / y; }
"""

RUN = r"""
#define OK(expr) do { hipError_t e=(expr); if (e!=hipSuccess) { \
    fprintf(stderr,"%s %s\n",#expr,hipGetErrorString(e)); exit(1); } } while(0)

constexpr int D = 512, H = 64, B = LARGE_SLAB ? 768 : 256, W = 128, Cap = 512, Pad = 32;
constexpr int MaxChunk = 3072, K = CHECK_NEXT ? 262144 : LARGE_SLAB ? 16384 : 65536, ExtraCap = 640;

struct Data {
    float q[B * H * D], sink[H];
    uint16_t w[(W + MaxChunk + B) * D];
    uint8_t packed[K * kv_row_bytes(kKvFp4, D)];
    int sel[MaxChunk * Cap];
    uint16_t before_kv[Pad], kv[kWin * ExtraCap * D], after_kv[Pad];
    float y[Pad + B * H * D + Pad];
};
static_assert(sizeof(Data) < (CHECK_NEXT ? 290 : LARGE_SLAB ? 232 : 160) * 1024 * 1024);

template<int ModeKind>
void launch_prod(Data* d, AttnRows ar, int T, int first, int cap) {
    constexpr float scale = 0.04419417382415922f;
    const int* ids = d->sel + (size_t) first * Cap;
    ar.t0 += first;
    AttnScratch scratch{d->kv, kWin, cap};
    if constexpr (ModeKind == 0) {
        sparse_attn_packed_kernel<8><<<dim3(H / 8, T), 256>>>(
            d->q, d->w, d->packed, ids, Cap, ar, d->sink, H, scale, d->y + Pad);
    } else if constexpr (ModeKind == 1) {
        mi50_prompt_attn_launch(d->q, d->w, ar.R ? d->packed : nullptr, ar.R ? ids : nullptr,
                                Cap, ar, d->sink, T, scale, d->y + Pad, nullptr, &scratch);
    } else {
        mi50_prompt_attn17_launch(d->q, d->w, ar.R ? d->packed : nullptr, ar.R ? ids : nullptr,
                                  Cap, ar, d->sink, T, scale, d->y + Pad, nullptr, &scratch, ModeKind - 1);
    }
}

#if SWEEP_VARIANTS
template<int G, int Threads, int BK, int PvGroup, int Step>
void launch_cfg(Data* d, AttnRows ar, int T, int first, int cap) {
    constexpr float scale = 0.04419417382415922f;
    const int* ids = d->sel + (size_t) first * Cap;
    ar.t0 += first;
    for (int f = 0; f < T; f += Step) {
        const int n = std::min(T - f, Step);
        AttnRows part{};
        const int most = mi50_att14::rows(part, ar, f, n);
        if (most > 0)
            unpack_sel_kernel<<<dim3(cdiv(most, kStage), n), kThreads>>>(
                d->packed, ids + (size_t) f * Cap, Cap, part, cap, d->kv);
        const size_t offset = (size_t) f * H * D;
        if (part.nwin[0] == 128 && part.nsel[0] == 512 && cap == 512) {
            mi50_att17::prompt<2, G, Threads, BK, PvGroup><<<dim3(H / G, n), Threads>>>(
                d->q + offset, d->w + (size_t) part.win0[0] * D, d->kv, cap, part, d->sink, scale, d->y + Pad + offset);
        } else if (part.nwin[0] == 128 && most == 0) {
            mi50_att17::prompt<1, G, Threads, BK, PvGroup><<<dim3(H / G, n), Threads>>>(
                d->q + offset, d->w + (size_t) part.win0[0] * D, nullptr, cap, part, d->sink, scale, d->y + Pad + offset);
        } else {
            mi50_att17::prompt<0, G, Threads, BK, PvGroup><<<dim3(H / G, n), Threads>>>(
                d->q + offset, d->w, most > 0 ? d->kv : nullptr, cap, part, d->sink, scale, d->y + Pad + offset);
        }
    }
}
#endif

struct Trial {
    const char* name;
    void (*f)(Data*, AttnRows, int, int, int);
    std::vector<float> us;
};

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <gpu_index>\n", argv[0]);
        return 1;
    }
    const int id = atoi(argv[1]);
    OK(hipSetDevice(id));
    hipDeviceProp_t prop{};
    OK(hipGetDeviceProperties(&prop, id));
    if (strncmp(prop.gcnArchName, "gfx906", 6) ||
        (prop.gcnArchName[6] && prop.gcnArchName[6] != ':') || prop.warpSize != 64) {
        fprintf(stderr, "expected gfx906 wave64, got %s wave%d\n", prop.gcnArchName, prop.warpSize);
        return 1;
    }
    printf("%s GPU%d sm=%d, 5 x 2 chunks, microseconds per chunk, slab=%d bytes=%zu\n",
           prop.gcnArchName, id, sm_count(), B, sizeof(Data));

    auto h = new Data{};
    Data* d = nullptr;
    OK(hipMalloc(&d, sizeof(Data)));

    std::mt19937 rng(1214);
    auto val = [&]() { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); };
    auto bf = [&]() { float x = val(); uint32_t u; memcpy(&u, &x, 4); return (uint16_t) (u >> 16); };
    for (float& x : h->q) x = val() * (CHECK_PLANES ? 0.02f : 1.f);
    for (float& x : h->sink) x = val() * 4.f;
    for (auto& x : h->w) x = bf();
    for (size_t i = 0; i < sizeof(h->packed); ++i)
        h->packed[i] = (i % 288) < 256 ? (uint8_t) (rng() & 255u) :
                       (uint8_t) (CHECK_PLANES ? 1 + rng() % 3u : rng() % 57u);
    OK(hipMemcpy(d, h, sizeof(Data), hipMemcpyHostToDevice));

    std::vector<float> ref(sizeof(h->y) / 4), got(ref.size());
    std::vector<Trial> trials = {
        {"packed8", launch_prod<0>, {}},
#if CHECK_NEXT
        {"att17_1", launch_prod<2>, {}},
        {"att17_2", launch_prod<3>, {}},
#if CHECK_PLANES
        {"att17_3", launch_prod<4>, {}},
#endif
#else
        {"att14",   launch_prod<1>, {}},
        {"att17",   launch_prod<2>, {}},
#endif
    };
#if SWEEP_VARIANTS
    trials.push_back({"g8_t512_b2_s16", launch_cfg<8, 512, 2, 8, 16>, {}});
    trials.push_back({"g8_t512_b2_p4",  launch_cfg<8, 512, 2, 4, 15>, {}});
    trials.push_back({"g8_t256_b2_s15", launch_cfg<8, 256, 2, 4, 15>, {}});
    trials.push_back({"g8_t256_b4_s15", launch_cfg<8, 256, 4, 4, 15>, {}});
    trials.push_back({"g16_t512_b2_s15",launch_cfg<16, 512, 2, 8, 15>, {}});
    trials.push_back({"g4_t256_b2_s15", launch_cfg<4, 256, 2, 4, 15>, {}});
#endif

    hipEvent_t ev_a, ev_b;
    OK(hipEventCreate(&ev_a));
    OK(hipEventCreate(&ev_b));

    struct Shape { int p0, t0, T, R, cap; bool measure; };
    const Shape shapes[] = {
#if CHECK_NEXT
        // Call the launchers directly even on partial inputs. Production's
        // outer gate keeps these on the previous path (tested separately).
        {0, 0, 17, 2, 512, false},
        {126, 0, 31, 0, 512, false},
        {127, 0, 31, 0, 512, false},
        {510, 0, 17, 1, 512, false},
        {511, 0, 17, 1, 512, false},
        {1022, 0, 31, 2, 512, false},
        {1023, 0, 31, 2, 512, false},
        {1016, 7, 16, 2, 512, false},
        {1016, 7, 17, 2, 512, false},
        {8192, 0, 33, 1, 640, false},
        {0, 0, 768, 1, 512, false},
        {131072, 0, 768, 1, 512, true},
        {258968, 0, 768, 2, 512, true},
        {258968, 2304, 753, 2, 512, true},
#if CHECK_PLANES
        // Full selections with one to fifteen live queries in the last
        // launch, on both 15- and 16-query stepping devices.
        {131072, 0, 17, 1, 512, false},
        {131072, 0, 29, 1, 512, false},
        {131072, 0, 30, 1, 512, false},
        {131072, 0, 31, 1, 512, false},
        {131072, 0, 32, 1, 512, false},
        {131072, 0, 33, 1, 512, false},
        {258968, 2304, 768, 2, 512, true},
#endif
#else
        // Guarded correctness & transition boundary cases (checked against independent packed8)
        {0, 0, 1, 1, 512, false},
        {0, 0, 15, 2, 512, false},
        {0, 0, 16, 1, 512, false},
        {0, 0, 17, 2, 512, false},
        {0, 0, 30, 1, 512, false},
        {0, 0, 31, 2, 512, false},
        {0, 0, 32, 1, 512, false},
        {23, 7, 31, 1, 512, false},
        {96, 9, 47, 2, 512, false},
        {0, 688, 33, 2, 512, false},
        {1007, 6, 36, 2, 512, false},
        {493, 2, 35, 1, 512, false},
        {1007, 0, 33, 2, 512, false},
        {96, 0, 33, 0, 512, false},
        {8192, 0, 16, 0, 512, false},
        {8192, 0, 17, 0, 512, false},
        {8192, 0, 33, 1, 640, false},  // non-512 scratch pitch -> Mode 0 fallback
        {261600, 0, 19, 2, 512, false},
        {0, 510, 257, 1, 512, false},
        // Timed single-slab shapes (matching att14 logs)
        {0, 0, 768, 1, 512, true},
        {0, 0, 768, 2, 512, true},
        {8192, 0, 768, 1, 512, true},
        {14000, 0, 768, 2, 512, true},
        {5120, 0, 768, 0, 512, true},
        {16000, 1, 753, 1, 512, true},
        // Timed realistic perf16e 3047-3072-row cold prefill chunks at 128K-256K
        {131072, 0, 3072, 1, 512, true},
        {131072, 0, 3072, 2, 512, true},
        {196608, 0, 3047, 2, 512, true},
        {258968, 0, 3072, 2, 512, true},
        {131072, 0, 3072, 0, 512, true},
#endif
    };

    for (auto shape : shapes) {
        const auto [p0, t0, T, R, cap, measure] = shape;
        AttnRows ar{};
        ar.gen = 1; ar.p0 = p0; ar.t0 = t0; ar.win = W; ar.R = R; ar.kcap = Cap;
        std::fill_n(h->sel, T * Cap, -1);
        for (int t = 0; t < T; ++t) {
            const int nk = R ? (p0 + t0 + t + 1) / R : 0;
            for (int i = 0; i < std::min(nk, Cap); ++i)
                h->sel[(size_t) t * Cap + i] = nk <= Cap ? i : (i * 137 + t * 17) % std::min(nk, K);
        }
        OK(hipMemcpy(d->sel, h->sel, (size_t) T * Cap * sizeof(int), hipMemcpyHostToDevice));

        // Verify bit-exact parity on first and last slab (and all slabs for small T).
        const int check_slabs = T <= 768 ? T : B;
        for (int first = 0; first < T; first += B) {
            if (T > 768 && first > 0 && first + B < T) continue;
            const int n = std::min(T - first, B);
            for (auto& c : trials) {
                OK(hipMemset(d->y, 0xa5, sizeof(h->y)));
                // NaN in the active range catches a missing write even if
                // both candidates and the reference skipped the same word.
                OK(hipMemset(d->y + Pad, 0xff, (size_t)n * H * D * sizeof(float)));
                OK(hipMemset(d->kv, 0xff, sizeof(h->kv)));
                OK(hipMemset(d->before_kv, 0xa5, sizeof(h->before_kv)));
                const int live = CHECK_PLANES ? mi50_att17::batch_step(n, sm_count(), kWin) : kWin;
                uint16_t* end_kv = cap == ExtraCap && live == kWin ?
                    d->after_kv : d->kv + (size_t) live * cap * D;
                OK(hipMemset(end_kv, 0xa5, sizeof(h->after_kv)));
                c.f(d, ar, n, first, cap);
                OK(hipGetLastError());
                uint16_t guards[2 * Pad];
                OK(hipMemcpy(guards, d->before_kv, sizeof(h->before_kv), hipMemcpyDeviceToHost));
                OK(hipMemcpy(guards + Pad, end_kv, sizeof(h->after_kv), hipMemcpyDeviceToHost));
                for (uint16_t v : guards) if (v != 0xa5a5u) {
                    printf("scratch overwrite %s T=%d R=%d cap=%d\n", c.name, n, R, cap);
                    return 2;
                }
                const int words = CHECK_NEXT ? 2 * Pad + n * H * D : (int)ref.size();
                OK(hipMemcpy(got.data(), d->y, words * sizeof(float), hipMemcpyDeviceToHost));
                if (&c == trials.data()) std::copy_n(got.begin(), words, ref.begin());
                for (int i = 0; i < words; ++i) {
                    const bool guard = i < Pad || i >= Pad + n * H * D;
                    uint32_t bits;
                    memcpy(&bits, &got[i], 4);
                    if ((guard ? bits != 0xa5a5a5a5u : !std::isfinite(got[i])) || memcmp(&ref[i], &got[i], 4)) {
                        printf("mismatch p0=%d t0=%d T=%d R=%d cap=%d %s offset=%d expected=%a got=%a\n",
                               p0, t0 + first, n, R, cap, c.name, i, ref[i], got[i]);
                        return 2;
                    }
                }
            }
            (void) check_slabs;
        }
        if (!measure) continue;

        // Rotate the timed variants. packed8 is correctness-only.
        const int start_idx = 1;
        const int count = (int) trials.size() - start_idx;
        for (int j = start_idx; j < (int) trials.size(); ++j) trials[j].us.clear();
        for (int r = 0; r < 5; ++r) {
            for (int j = 0; j < count; ++j) {
                auto& c = trials[start_idx + (j + (CHECK_PLANES ? r : 3 * r)) % count];
                OK(hipEventRecord(ev_a));
                for (int z = 0; z < 2; ++z)
                    for (int first = 0; first < T; first += B)
                        c.f(d, ar, std::min(T - first, B), first, cap);
                OK(hipEventRecord(ev_b));
                OK(hipEventSynchronize(ev_b));
                float ms = 0.f;
                OK(hipEventElapsedTime(&ms, ev_a, ev_b));
                c.us.push_back(ms * 500.f);
            }
        }
        for (int j = start_idx; j < (int) trials.size(); ++j) {
            auto& c = trials[j];
            std::sort(c.us.begin(), c.us.end());
            const float base_med = trials[start_idx].us[2];
            printf("%d %d %d %d %s %.4f %.4f %.4f %+.2f%% exact=%d\n",
                   p0, t0, T, R, c.name, c.us[2], c.us.front(), c.us.back(),
                   100.f * (c.us[2] / base_med - 1.f), T * H * D);
        }
        fflush(stdout);
    }

    OK(hipEventDestroy(ev_a));
    OK(hipEventDestroy(ev_b));
    OK(hipFree(d));
    delete h;
    printf("exact %zu guarded cases per mode\n", sizeof(shapes) / sizeof(shapes[0]));
    return 0;
}
"""


def host_test_source():
    kernels = (SRC / "ds4_kernels.cu").read_text(encoding="utf-8")
    header = (SRC / "ds4_kernels.cuh").read_text(encoding="utf-8")
    inc14 = (SRC / "ds4_att14.inc").read_text(encoding="utf-8")
    att17 = (SRC / "ds4_att17.cuh").read_text(encoding="utf-8")
    return (
        HOST_HEAD
        + header[header.index("struct AttnScratch {"):header.index("void sparse_attn(")]
        + "namespace mi50_att14 {\n" + function_body(inc14, "inline int rows(") + "}\n"
        + "namespace mi50_att17 {\n" + function_body(att17, "inline int batch_step(") + "}\n"
        + function_body(kernels, "static int mi50_attn17_mode(")
        + function_body(kernels, "static bool mi50_prompt_attention17(")
        + HOST_MOCK
        + function_body(kernels, "static void mi50_prompt_attn17_launch(")
        + HOST_MAIN
    )


HOST_HEAD = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

constexpr int kWin = 16;
static bool g_supported = true;
static int g_sm = 60;
static bool mi50_wave64() { return g_supported; }
static int sm_count() { return g_sm; }
"""

HOST_MOCK = r"""
using cudaStream_t = int;
constexpr int kStage = 16, kThreads = 256;
static int cdiv(int x, int y) { return (x + y - 1) / y; }
struct dim3 { int x, y; dim3(int x_, int y_) : x(x_), y(y_) {} };
#define strata_ds4_launch(kernel, grid, block, sh, s, ...) kernel(grid, block, sh, s, __VA_ARGS__)

static_assert(kAttnScratchT == kWin);
constexpr int HQ = 64 * 512;
static float g_q[768 * HQ], g_out[768 * HQ], g_sink[64];
static uint16_t g_win[1537 * 512], g_storage;
static uint8_t g_ckv;
static int g_ids[768 * 512];
static int g_first, g_cap, g_step, g_T;
static bool g_unpacked, g_planes;
static AttnRows g_input;

static void unpack_sel_kernel(dim3 grid, int block, int sh, int stream, const uint8_t* keys,
                              const int* sel, int stride, AttnRows part, int pitch, uint16_t* dst) {
    assert(!g_unpacked && g_input.R && block == 256 && sh == 0 && stream == 7);
    assert(grid.y == std::min(g_T - g_first, g_step));
    assert(grid.x == cdiv(part.nsel[grid.y - 1], kStage));
    assert(keys == &g_ckv && sel == g_ids + (size_t) g_first * 512 && stride == 512);
    assert(!part.gen && pitch == g_cap && dst == &g_storage);
    g_unpacked = true;
}

namespace mi50_att17 {
static void unpack_planes(dim3 grid, int block, int sh, int stream, const uint8_t* keys,
                          const int* sel, uint16_t* dst) {
    assert(!g_unpacked && !g_planes && g_cap == 512 && grid.x == 32);
    assert(grid.y == std::min(g_T - g_first, g_step));
    assert(block == 256 && sh == 0 && stream == 7 && keys == &g_ckv);
    assert(sel == g_ids + (size_t) g_first * 512 && dst == &g_storage);
    g_planes = g_unpacked = true;
}

template<int Mode, int G, int Threads, int BK, int PvGroup, bool Fast = false, bool Planes = false>
static void prompt(dim3 grid, int block, int sh, int stream, const float* query, const uint16_t* window,
                   const uint16_t* kv, int pitch, AttnRows part, const float* bias, float scale, float* dst) {
    const int n = std::min(g_T - g_first, g_step);
    const long long end0 = g_input.p0 + g_input.t0 + g_first + 1;
    const long long end_last = g_input.p0 + g_input.t0 + g_first + n;
    const int most_sel = g_input.R ? (int) std::min<long long>(512, end_last / g_input.R) : 0;
    const int expected_mode =
        (end0 >= 128 && g_input.R && end0 / g_input.R >= 512 && g_cap == 512) ? 2 :
        (end0 >= 128 && most_sel == 0) ? 1 : 0;
    assert(Mode == expected_mode);
    assert(Fast == (mi50_attn17_mode() >= 2 && expected_mode == 2));
    const bool full = g_input.R && g_input.p0 + g_input.t0 + 1 >= 512 * g_input.R;
    assert(Planes == (mi50_attn17_mode() == 3 && full && g_cap == 512 && g_T > kWin));
    assert(g_planes == Planes);
    assert(G == 4 && Threads == 256 && BK == 2 && PvGroup == (Planes ? 16 : Fast ? 8 : 4));
    assert(block == 256 && sh == 0 && stream == 7);
    assert(grid.x == 16 && grid.y == n);
    assert(window == g_win + (Mode != 0 ? (size_t) (g_input.t0 + g_first + 1) * 512 : 0));
    assert(query == g_q + (size_t) g_first * HQ && dst == g_out + (size_t) g_first * HQ);
    assert(bias == g_sink && scale == 0.5f && pitch == g_cap && !part.gen);
    assert(g_unpacked == (most_sel > 0));
    assert(kv == (most_sel > 0 ? &g_storage : nullptr));
    g_planes = g_unpacked = false;
    g_first += n;
}
}  // namespace mi50_att17
"""

HOST_MAIN = r"""
static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline float butterfly32(float v[32]) {
    float cur[32];
    for (int i = 0; i < 32; ++i) cur[i] = v[i];
    for (int o : {16, 8, 4, 2, 1}) {
        float nxt[32];
        for (int i = 0; i < 32; ++i) nxt[i] = cur[i] + cur[i ^ o];
        for (int i = 0; i < 32; ++i) cur[i] = nxt[i];
    }
    return cur[0];
}

// Bit-exact numerical order verification of att17's Q_s LDS indexing, QK^T
// 4x2 inner loop, 64-row softmax tiles and PV loop against packed_kernel order.
static void verify_numerical_order() {
    constexpr int D = 512, G = 4;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> q(G * D), sink(G);
    for (float& x : q) x = dist(rng);
    for (float& x : sink) x = dist(rng) * 3.f;
    for (int total : {1, 37, 64, 128, 129, 193, 640}) {
        std::vector<uint16_t> kv((size_t) total * D);
        for (auto& x : kv) {
            float f = dist(rng);
            uint32_t u;
            std::memcpy(&u, &f, 4);
            x = (uint16_t) (u >> 16);
        }
        const float scale = 0.04419417382415922f;
        std::vector<float> ref(G * D, 0.f), got(G * D, 0.f);

        // Reference: sparse_attn_packed_kernel / att14 order
        for (int h = 0; h < G; ++h) {
            float peak = -1.e30f, den = 0.f;
            std::vector<float> o(D, 0.f);
            for (int tile = 0; tile < total; tile += 64) {
                const int nt = std::min(64, total - tile);
                float sc[64];
                for (int r = 0; r < nt; ++r) {
                    float lane_dot[32];
                    for (int lane = 0; lane < 32; ++lane) {
                        float acc = 0.f;
                        for (int x = 0; x < 16; ++x)
                            acc = std::fma(q[h * D + lane * 16 + x], bf16_to_f32(kv[(tile + r) * D + lane * 16 + x]), acc);
                        lane_dot[lane] = acc;
                    }
                    sc[r] = butterfly32(lane_dot) * scale;
                }
                float m = peak;
                for (int r = 0; r < nt; ++r) m = std::fmax(m, sc[r]);
                float prob[64], ab[32] = {};
                for (int lane = 0; lane < 32; ++lane) {
                    const float s0 = lane < nt ? sc[lane] : -INFINITY;
                    const float s1 = lane + 32 < nt ? sc[lane + 32] : -INFINITY;
                    prob[lane] = std::exp(s0 - m);
                    prob[lane + 32] = std::exp(s1 - m);
                    ab[lane] = prob[lane] + prob[lane + 32];
                }
                const float adjust = std::exp(peak - m);
                den = std::fma(den, adjust, butterfly32(ab));
                peak = m;
                for (int d = 0; d < D; ++d) o[d] *= adjust;
                for (int r = 0; r < nt; ++r)
                    for (int d = 0; d < D; ++d)
                        o[d] = std::fma(prob[r], bf16_to_f32(kv[(tile + r) * D + d]), o[d]);
            }
            const float div = den + std::exp(sink[h] - peak);
            for (int d = 0; d < D; ++d) ref[h * D + d] = o[d] / div;
        }

        // Candidate: att17 LDS-Q layout + BK=2 half/sub QK^T + transposed prob[r][h] PV
        float q_s[G][4][32][4];
        for (int tid = 0; tid < 256; ++tid) {
            const int qh0 = tid >> 7, qd4 = tid & 127, qlane = qd4 >> 2, qq4_wr = qd4 & 3;
            for (int pass = 0; pass < G / 2; ++pass) {
                const int h_loc = pass * 2 + qh0;
                for (int c = 0; c < 4; ++c) q_s[h_loc][qq4_wr][qlane][c] = q[h_loc * D + qd4 * 4 + c];
            }
        }
        float peak[G], den[G], divisor[G];
        for (int h = 0; h < G; ++h) { peak[h] = -1.e30f; den[h] = 0.f; }
        std::vector<float> o(G * D, 0.f);
        for (int tile = 0; tile < total; tile += 64) {
            const int nt = std::min(64, total - tile);
            float scores[G][64] = {};
            for (int r = 0; r < nt; r += 16) {
                for (int wp = 0; wp < 8; ++wp) {
                    float lane_dot[G][2][32] = {};
                    for (int lane = 0; lane < 32; ++lane) {
                        for (int half = 0; half < 2; ++half) {
                            uint32_t raw[2][4] = {};
                            for (int k = 0; k < 2; ++k) {
                                const int pos = r + k * 8 + wp;
                                if (pos < nt)
                                    std::memcpy(raw[k], &kv[(tile + pos) * D + lane * 16 + half * 8], 16);
                            }
                            for (int sub = 0; sub < 2; ++sub) {
                                float kvv[2][4];
                                for (int k = 0; k < 2; ++k) {
                                    const uint32_t u0 = raw[k][2 * sub], u1 = raw[k][2 * sub + 1];
                                    kvv[k][0] = bf16_to_f32((uint16_t) u0);
                                    kvv[k][1] = bf16_to_f32((uint16_t) (u0 >> 16));
                                    kvv[k][2] = bf16_to_f32((uint16_t) u1);
                                    kvv[k][3] = bf16_to_f32((uint16_t) (u1 >> 16));
                                }
                                const int qq4 = half * 2 + sub;
                                for (int h = 0; h < G; ++h)
                                    for (int k = 0; k < 2; ++k)
                                        for (int c = 0; c < 4; ++c)
                                            lane_dot[h][k][lane] = std::fma(q_s[h][qq4][lane][c], kvv[k][c], lane_dot[h][k][lane]);
                            }
                        }
                    }
                    for (int k = 0; k < 2; ++k) {
                        const int pos = r + k * 8 + wp;
                        if (pos < nt)
                            for (int h = 0; h < G; ++h)
                                scores[h][pos] = butterfly32(lane_dot[h][k]) * scale;
                    }
                }
            }
            float prob[64][G] = {}, factor[G];
            for (int h = 0; h < G; ++h) {
                float m = peak[h];
                for (int r = 0; r < nt; ++r) m = std::fmax(m, scores[h][r]);
                float ab[32] = {};
                for (int lane = 0; lane < 32; ++lane) {
                    const float s0 = lane < nt ? scores[h][lane] : -INFINITY;
                    const float s1 = lane + 32 < nt ? scores[h][lane + 32] : -INFINITY;
                    prob[lane][h] = std::exp(s0 - m);
                    prob[lane + 32][h] = std::exp(s1 - m);
                    ab[lane] = prob[lane][h] + prob[lane + 32][h];
                }
                const float adjust = std::exp(peak[h] - m);
                den[h] = std::fma(den[h], adjust, butterfly32(ab));
                peak[h] = m;
                factor[h] = adjust;
                if (tile + 64 >= total) divisor[h] = den[h] + std::exp(sink[h] - peak[h]);
            }
            for (int h = 0; h < G; ++h)
                for (int d = 0; d < D; ++d) o[h * D + d] *= factor[h];
            for (int r = 0; r < nt; ++r)
                for (int d = 0; d < D; ++d) {
                    const float val = bf16_to_f32(kv[(tile + r) * D + d]);
                    for (int h = 0; h < G; ++h)
                        o[h * D + d] = std::fma(prob[r][h], val, o[h * D + d]);
                }
        }
        for (int h = 0; h < G; ++h)
            for (int d = 0; d < D; ++d) got[h * D + d] = o[h * D + d] / divisor[h];
        assert(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0);
    }
}

int main(int argc, char** argv) {
    const bool enabled = argc == 2;
    assert(mi50_attn17_mode() == (enabled ? std::atoi(argv[1]) : 0));
    uint16_t data{};
    int idx{};
    AttnScratch scratch{&data, 16, 512};
    AttnRows ar{};
    ar.gen = 1; ar.kcap = 512; ar.win = 128; ar.R = 2;

    auto valid = [&](int T = 768, int h = 64, int d = 512, int stride = 512, int g = 0) {
        return mi50_prompt_attention17(ar, h, d, T, stride, &scratch, &data, &idx, g);
    };
    assert(!valid());
    for (int ratio : {0, 1, 2}) {
        ar.R = ratio;
        ar.p0 = std::max(128, ratio * 512) - 2;
        assert(!valid());
        ar.t0 = 1;
        assert(valid() == enabled);
        ar.t0 = 0;
        ++ar.p0;
        assert(valid() == enabled);
    }
    g_supported = false; assert(!valid()); g_supported = true;
    for (int n : {-1, 0, 1, 2, 16, 4097}) assert(!valid(n));
    assert(!valid(768, 32) && !valid(768, 64, 128) && !valid(768, 64, 512, 511));
    for (int g : {-1, 1, 2, 4, 8}) assert(!valid(768, 64, 512, 512, g));
    assert(!mi50_prompt_attention17(ar, 64, 512, 768, 512, nullptr, &data, &idx, 0));
    assert(!mi50_prompt_attention17(ar, 64, 512, 768, 512, &scratch, nullptr, &idx, 0));
    assert(!mi50_prompt_attention17(ar, 64, 512, 768, 512, &scratch, &data, nullptr, 0));
    scratch.max_t = 15; assert(!valid()); scratch.max_t = 16;
    scratch.cap = 511; assert(!valid()); scratch.cap = 512;
    scratch.rows = nullptr; assert(!valid()); scratch.rows = &data;
    ar.gen = 0; assert(!valid()); ar.gen = 1;
    ar.kcap = 513; assert(!valid()); ar.kcap = 512;
    ar.win = 32; assert(!valid()); ar.win = 128;
    ar.R = -1; assert(!valid()); ar.R = 0;
    assert(mi50_prompt_attention17(ar, 64, 512, 768, 512, &scratch, nullptr, nullptr, 0) == enabled);
    ar.p0 = -1; assert(!valid()); ar.p0 = 1023;
    ar.t0 = -1; assert(!valid()); ar.t0 = 0;
    ar.p0 = 0x80000000LL; assert(!valid()); ar.p0 = 1023;
    ar.t0 = 65537; assert(!valid()); ar.t0 = 0;
    ar.R = 3; assert(!valid()); ar.R = 2;

    // Check CU-aligned stepping on MI50 (60 CUs) and MI60 (64 CUs)
    assert(mi50_att17::batch_step(16, 60, 16) == 16);
    assert(mi50_att17::batch_step(17, 60, 16) == 15);
    assert(mi50_att17::batch_step(768, 60, 16) == 15);
    assert(mi50_att17::batch_step(3072, 60, 16) == 15);
    assert(mi50_att17::batch_step(768, 64, 16) == 16);
    assert(mi50_att17::batch_step(768, 60, 12) == 12);

    // Exhaustive launch-loop & Mode dispatch check across SM counts, ratios, transitions, and chunk sizes
    for (int sm : {60, 64})
    for (int T : {16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 79, 753, 768})
    for (int ratio : {0, 1, 2})
    for (int pos : {0, 120, 126, 127, 495, 510, 511, 1007, 1022, 1023, 131072, 258968})
    for (int start : {0, 7, 768})
    for (int pitch : {512, 640}) {
        g_sm = sm; g_T = T; g_cap = pitch;
        g_step = mi50_att17::batch_step(T, sm, kWin);
        g_input = ar; g_input.p0 = pos; g_input.t0 = start; g_input.R = ratio;
        g_first = 0; g_unpacked = false;
        AttnScratch scr{&g_storage, kWin, pitch};
        mi50_prompt_attn17_launch(g_q, g_win, ratio ? &g_ckv : nullptr, ratio ? g_ids : nullptr, 512,
                                  g_input, g_sink, T, 0.5f, g_out, 7, &scr, mi50_attn17_mode());
        assert(!g_unpacked && g_first == T);
    }

    if (enabled) verify_numerical_order();
    std::printf("host_test ok (enabled=%d)\n", int(enabled));
    return 0;
}
"""


def find_cxx():
    env_cxx = os.environ.get("CXX")
    if env_cxx and shutil.which(env_cxx):
        return ("posix", env_cxx)
    for name in ("g++", "clang++", "c++"):
        path = shutil.which(name)
        if path:
            return ("posix", path)
    if os.name == "nt":
        for vs in (
            Path(r"C:\Program Files\Microsoft Visual Studio"),
            Path(r"C:\Program Files (x86)\Microsoft Visual Studio"),
        ):
            if not vs.exists():
                continue
            for vcvars in sorted(vs.glob(r"*\*\VC\Auxiliary\Build\vcvars64.bat"), reverse=True):
                return ("msvc", str(vcvars))
    return (None, None)


def run_host_test():
    # 1. Verify both att14 and att17 emitters extract cleanly from current production files
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import mi50_att14
    s14 = mi50_att14.source(large=False)
    assert "mi50_prompt_attn_launch" in s14 and "mi50_att17" not in s14
    for large in (False, True):
        for sweep in (False, True):
            s17 = source(large=large, sweep=sweep)
            assert "mi50_prompt_attn17_launch" in s17 and "mi50_att17::prompt" in s17

    # 2. Compile and run host dispatch + numerical-order test
    kind, compiler = find_cxx()
    if kind is None:
        raise RuntimeError("No C++17 compiler found for --host-test")
    cpp = host_test_source()
    with tempfile.TemporaryDirectory(prefix="strata-att17-") as tmp:
        src_path = Path(tmp) / "att17_host.cpp"
        exe_path = Path(tmp) / ("att17_host.exe" if os.name == "nt" else "att17_host")
        src_path.write_text(cpp, encoding="utf-8")
        if kind == "posix":
            flags = ["-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror"]
            if os.environ.get("UBSAN") == "1":
                flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
            subprocess.run([compiler, *flags, str(src_path), "-o", str(exe_path)], check=True)
        else:
            bat = Path(tmp) / "build.bat"
            bat.write_text(
                f'@echo off\ncall "{compiler}" >nul || exit /b 1\n'
                f'cl /nologo /std:c++17 /O2 /W4 /WX /EHsc /D_CRT_SECURE_NO_WARNINGS "{src_path}" /Fe:"{exe_path}"\n',
                encoding="utf-8",
            )
            subprocess.run(["cmd.exe", "/c", str(bat)], cwd=tmp, check=True)
        for mode in ("", "0", "4", "10", "02", "2 ", "03", "3 ", "1", "2", "3"):
            env = dict(os.environ, DS4_MI50_ATTN17=mode)
            args = [str(exe_path), mode] if mode in ("1", "2", "3") else [str(exe_path)]
            res = subprocess.run(args, env=env, check=True, capture_output=True, text=True)
            print(f"[DS4_MI50_ATTN17={mode!r}] {res.stdout.strip()}")
    print("mi50_att17 host-test PASS (att14 emitter intact, dispatch guards + CU stepping + bit-exact order verified)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--emit", type=Path, help="write standalone HIP parity + microbenchmark source")
    parser.add_argument("--large", action="store_true", help="use full 768-row slab (requires ~232 MiB free)")
    parser.add_argument("--sweep", action="store_true", help="also benchmark G/Threads/BK/Step variants")
    parser.add_argument("--next", action="store_true", help="compare att17=1 vs =2 on 768-row slabs with packed8 parity")
    parser.add_argument("--planes", action="store_true", help="compare production att17=1/2/3 with packed8 parity")
    parser.add_argument("--host-test", action="store_true", help="run host C++ dispatch and bit-exact order tests")
    args = parser.parse_args()
    if not args.emit and not args.host_test:
        parser.error("specify --emit FILE.cu and/or --host-test")
    if (args.next or args.planes) and args.sweep:
        parser.error("--next/--planes and --sweep are separate benchmarks")
    if args.emit:
        args.emit.parent.mkdir(parents=True, exist_ok=True)
        args.emit.write_text(source(large=args.large, sweep=args.sweep, next_mode=args.next, planes=args.planes),
                             encoding="utf-8")
    if args.host_test:
        run_host_test()
