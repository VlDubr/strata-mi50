"""Offline CPU replay of the emitted MI50 publication probe.

The host program extracts the real dispatch and routing kernels from the
source emitted by mi50_publish17.py, including the probe-only 1024-thread
kernel, and runs every logical thread with cooperative ucontext lanes.  It
checks mapped-request parity (x, ids, w, plan, T, na, seq), fence counts and
launch shapes for the separate, fused-512 and fused-1024 paths.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from . import mi50_publish17 as publisher
else:
    import mi50_publish17 as publisher

CXX = os.environ.get("CXX", "c++" if shutil.which("c++") else "g++")


def extract(text, start):
    i = text.index(start)
    return text[i:text.index("\n}", i) + 2]


def host_program():
    src = publisher.source()
    req = src[src.index("struct Req {"):src.index("\n};", src.index("struct Req {")) + 3]
    return "\n".join((
        CPU,
        req,
        extract(src, "__device__ __forceinline__ int route_fallback_pick"),
        extract(src, "__device__ __forceinline__ void publish_request"),
        extract(src, "template<int InlineRows>\n__global__ void __launch_bounds__(512) route_publish_kernel("),
        extract(src, "template<int InlineRows>\n__global__ void __launch_bounds__(1024) route_publish_kernel_1024("),
        extract(src, "__global__ void publish_kernel("),
        extract(src, "void route_publish(const float* logits"),
        extract(src, "void route_publish_wide(const float* logits"),
        CHECK,
    ))


CPU = r"""
#include <cassert>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <functional>
#include <ucontext.h>

#define STRATA_USE_HIP 1
#define STRATA_EXPERIMENTAL_GFX906 1
#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
using cudaStream_t = void*;
struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
struct Index { int x; } blockIdx, threadIdx, blockDim;
constexpr int kWin = 16, kPicks = 8, kMaxDim = 8192, kAhead = 24, kSigVals = 9;
static int g_router_bad;
static constexpr int kMaxThreads = 1024;
static ucontext_t scheduler, lane[kMaxThreads];
static char stacks[kMaxThreads][32768];
static int fences[kMaxThreads], launches, done;
static int launch_blocks[4], launch_threads[4];
static std::function<void()> run;
// 0 runnable, 1 block barrier, 2 warp barrier (shfl), 3 finished.
static int wait_state[kMaxThreads];
static int phases;
static void yield_warp() {
    wait_state[threadIdx.x] = 2;
    swapcontext(&lane[threadIdx.x], &scheduler);
}
static void __syncthreads() {
    wait_state[threadIdx.x] = 1;
    swapcontext(&lane[threadIdx.x], &scheduler);
}
static void __threadfence_system() { ++fences[threadIdx.x]; }
template<class T> T __shfl_xor_sync(unsigned, T x, int offset) {
    static T value[kMaxThreads];
    value[threadIdx.x] = x;
    yield_warp();
    T other = value[threadIdx.x ^ offset];
    yield_warp();
    return other;
}
static void entry() {
    run();
    wait_state[threadIdx.x] = 3;
}
template<class F, class... A>
void strata_ds4_launch(F kernel, int blocks, int threads, int, cudaStream_t, A... args) {
    assert(threads == 1 || threads == 512 || threads == 1024);
    assert(blocks >= 1 && blocks <= 2);
    if (launches < 4) {
        launch_blocks[launches] = blocks;
        launch_threads[launches] = threads;
    }
    ++launches;
    run = [=] { kernel(args...); };
    blockDim.x = threads;
    for (blockIdx.x = 0; blockIdx.x < blocks; ++blockIdx.x) {
        for (int i = 0; i < threads; ++i) {
            wait_state[i] = 0;
            getcontext(&lane[i]);
            lane[i].uc_stack.ss_sp = stacks[i];
            lane[i].uc_stack.ss_size = sizeof(stacks[i]);
            lane[i].uc_link = &scheduler;
            makecontext(&lane[i], entry, 0);
        }
        done = 0;
        for (phases = 0;; ++phases) {
            assert(phases < 4096);
            for (int step = 0; step < threads; ++step) {
                const int i = (phases & 1) ? step : threads - 1 - step;
                if (wait_state[i] != 0) continue;
                threadIdx.x = i;
                swapcontext(&scheduler, &lane[i]);
            }
            int finished = 0, runnable = 0, block_wait = 0, warp_wait = 0;
            for (int i = 0; i < threads; ++i) {
                if (wait_state[i] == 0) ++runnable;
                else if (wait_state[i] == 1) ++block_wait;
                else if (wait_state[i] == 2) ++warp_wait;
                else if (wait_state[i] == 3) ++finished;
                else std::abort();
            }
            if (finished == threads) {
                done = threads;
                break;
            }
            bool released = false;
            for (int w = 0; w * 32 < threads; ++w) {
                const int lanes = threads - w * 32 < 32 ? threads - w * 32 : 32;
                int waiting = 0;
                for (int l = 0; l < lanes; ++l)
                    if (wait_state[w * 32 + l] == 2) ++waiting;
                if (waiting == lanes) {
                    for (int l = 0; l < lanes; ++l) wait_state[w * 32 + l] = 0;
                    released = true;
                }
            }
            if (released) continue;
            if (runnable == 0 && warp_wait == 0 && block_wait > 0 && block_wait + finished == threads) {
                for (int i = 0; i < threads; ++i)
                    if (wait_state[i] == 1) wait_state[i] = 0;
                continue;
            }
            assert(false && "deadlock or divergent warp barrier");
        }
        assert(done == threads);
    }
}
void route_publish_sig_kernel(...) { std::abort(); }
"""

CHECK = r"""
constexpr int D = 5120, N = 384;
struct Output {
    int ids[kWin*kPicks];
    float weight[kWin*kPicks];
    unsigned long long plan[kWin*kPicks];
    Req request;
};
static Output results[3];
static float lg[kWin*1024], x[kWin*D], bias[N], alt[N];
static unsigned long long resident[N];
static int seq_counter = 1;

static void prep(int cpu, int pattern) {
    for (int i = 0; i < N; ++i) {
        resident[i] = cpu == 2 || (cpu == 1 && i % 4 == 0) ? 0ull : 0x10000ull + 256ull * (unsigned) i;
        bias[i] = 0;
        alt[i] = 0;
    }
    for (int i = 0; i < kWin * 1024; ++i) lg[i] = 0;
    for (int t = 0; t < 2; ++t)
        for (int i = 0; i < D; ++i) x[t * D + i] = float(t * D + i + 1);
    if (pattern == 1) {
        for (int i = 0; i < N; ++i) {
            bias[i] = float(i % 5) * 0.001f;
            alt[i] = bias[i];
        }
        alt[371] = 100.0f;
        for (int t = 0; t < 2; ++t)
            for (int i = 0; i < 1024; ++i)
                lg[t * 1024 + i] = float((i * 257 + 73 * t) % 491 - 200) / 10.0f;
    } else if (pattern == 2) {
        lg[0 * 1024 + 4] = 100.0f;
        lg[1 * 1024 + 1] = 100.0f;
        lg[1 * 1024 + 2] = 99.0f;
        lg[1 * 1024 + 3] = 98.0f;
        lg[1 * 1024 + 5] = 97.0f;
        lg[1 * 1024 + 6] = 96.0f;
    }
}

static void run_mode(int mode, int T, int k, unsigned seq, unsigned vl, unsigned bos) {
    if (mode == 2) {
        route_publish_wide(lg, bias, N, k, T, 1.25f, resident, x, D,
                           results[mode].ids, results[mode].weight, results[mode].plan,
                           &results[mode].request, seq, nullptr, alt, vl, 2, 1, 0, alt, bos);
    } else {
        route_publish(lg, bias, N, k, T, 1.25f, resident, x, D,
                      results[mode].ids, results[mode].weight, results[mode].plan,
                      &results[mode].request, seq, nullptr, alt, vl, 2, 1, 0, alt, bos, mode == 1);
    }
}

static void trial(int T, int cpu, int pattern, unsigned vl, unsigned bos, int k) {
    prep(cpu, pattern);
    const int modes = T == 2 ? 3 : 2;
    const unsigned seq = 31u + unsigned(seq_counter++);
    for (int mode = 0; mode < modes; ++mode) {
        std::memset(&results[mode], 0xa5, sizeof(Output));
        std::memset(fences, 0, sizeof(fences));
        launches = 0;
        for (int i = 0; i < 4; ++i) {
            launch_blocks[i] = -1;
            launch_threads[i] = -1;
        }
        g_router_bad = 0;
        run_mode(mode, T, k, seq, vl, bos);
        if (mode == 0) {
            assert(launches == 2);
            assert(launch_blocks[0] == T && launch_threads[0] == 512);
            assert(launch_blocks[1] == 1 && launch_threads[1] == 1);
            assert(fences[0] == 2);
            for (int i = 1; i < kMaxThreads; ++i) assert(fences[i] == 0);
        } else if (mode == 1) {
            assert(launches == 1);
            assert(launch_blocks[0] == 1 && launch_threads[0] == 512);
        } else {
            assert(launches == 1);
            assert(launch_blocks[0] == 1 && launch_threads[0] == 1024);
        }
        assert(g_router_bad == 0);
        const Req& r = results[mode].request;
        assert(r.seq == seq && r.T == T && r.na[0] == 2 && r.na[1] == 1);
        bool row_cpu[2] = {false, false};
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < k; ++i) {
                const int id = results[mode].ids[t * kPicks + i];
                assert(id >= 0 && id < N);
                assert(r.ids[t][i] == id);
                assert(results[mode].weight[t * kPicks + i] == r.w[t][i]);
                assert(results[mode].plan[t * kPicks + i] == resident[id]);
                if (!resident[id]) row_cpu[t] = true;
            }
            if (row_cpu[t]) {
                assert(!std::memcmp(r.x[t], x + t * D, D * sizeof(float)));
            } else {
                const unsigned char* xb = (const unsigned char*) r.x[t];
                for (int i = 0; i < D * 4; ++i) assert(xb[i] == 0xa5);
            }
        }
        if (pattern == 2) assert(row_cpu[0] && !row_cpu[1]);
        if (pattern == 1 && (bos & 1u)) assert(results[mode].ids[0] == 371);
        if (pattern == 1 && !(bos & 1u) && (vl & 2u)) assert(results[mode].ids[kPicks] == 371);
        if (mode > 0) {
            const int width = mode == 2 ? 512 : 512 / T;
            assert(fences[0] == 3);
            for (int t = 0; t < T; ++t) {
                for (int i = 0; i < width; ++i) {
                    if (t == 0 && i == 0) continue;
                    assert(fences[t * width + i] == ((row_cpu[t] || i == 0) ? 1 : 0));
                }
            }
            assert(!std::memcmp(&results[0], &results[mode], sizeof(Output)));
        }
    }
}

int main() {
    trial(2, 0, 0, 2, 1, 5);
    trial(2, 1, 0, 2, 1, 5);
    trial(2, 2, 0, 2, 1, 5);
    trial(2, 1, 1, 2, 1, 5);
    trial(2, 1, 1, 0, 1, 5);
    trial(2, 1, 2, 2, 1, 5);
    trial(2, 2, 0, 2, 1, 8);
    trial(1, 0, 0, 2, 1, 5);
    trial(1, 1, 0, 2, 1, 5);
    trial(1, 2, 0, 2, 1, 5);
    trial(1, 1, 1, 2, 1, 5);
}
"""


def sweep_host_program():
    src = publisher.sweep_source()
    req = src[src.index("struct Req {"):src.index("\n};", src.index("struct Req {")) + 3]
    parts = [
        CPU,
        req,
        extract(src, "__device__ __forceinline__ int route_fallback_pick"),
        extract(src, "__device__ __forceinline__ void publish_request"),
        extract(src, "template<int InlineRows>\n__global__ void __launch_bounds__(512) route_publish_kernel("),
    ]
    for _, name, _, _ in publisher.SWEEP_VARIANTS:
        parts.append(extract(
            src,
            "template<int InlineRows>\n__global__ void __launch_bounds__(512) %s(" % name,
        ))
    parts.extend((
        extract(src, "__global__ void publish_kernel("),
        extract(src, "void route_publish(const float* logits"),
        extract(src, "template<int InlineRows>\nvoid route_publish_variant("),
        CHECK_SWEEP,
    ))
    return "\n".join(parts)


CHECK_SWEEP = r"""
constexpr int D = 5120, N = 384, M = 7;
struct alignas(16) Output {
    int ids[kWin*kPicks];
    float weight[kWin*kPicks];
    unsigned long long plan[kWin*kPicks];
    Req request;
};
static Output results[M];
static float lg[kWin*1024], bias[N], alt[N];
alignas(16) static float xbuf[kWin*D];
static unsigned long long resident[N];
static int seq_counter = 1;

static unsigned fbits(float v) {
    unsigned u;
    std::memcpy(&u, &v, 4);
    return u;
}

static void fill_x() {
    for (int i = 0; i < kWin * D; ++i) xbuf[i] = float((i * 37) % 251) * 0.125f - 3.0f;
}

static void zero_all() {
    for (int i = 0; i < kWin * 1024; ++i) lg[i] = 0;
    for (int i = 0; i < N; ++i) {
        resident[i] = 0x10000ull + 256ull * (unsigned) i;
        bias[i] = 0;
        alt[i] = 0;
    }
}

static void prep_forced(int T, int cpu_rows) {
    zero_all();
    fill_x();
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < 5; ++i) lg[t * 1024 + t * 5 + i] = 100.0f - 10.0f * i;
    if (cpu_rows >= 1) resident[0] = 0ull;
    if (T == 2 && cpu_rows >= 2) resident[5] = 0ull;
}

static void prep_random(int T, int pattern) {
    for (int i = 0; i < N; ++i) {
        resident[i] = pattern == 0 ? 0x10000ull + 256ull * (unsigned) i
                      : pattern == 1 ? ((i % 4 == 0) ? 0ull : 0x10000ull + 256ull * (unsigned) i)
                                     : 0ull;
        bias[i] = float(i % 5) * 0.001f;
        alt[i] = bias[i];
    }
    alt[371] = 100.0f;
    for (int i = 0; i < kWin * 1024; ++i) lg[i] = 0;
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < 1024; ++i)
            lg[t * 1024 + i] = float((i * 257 + 73 * t) % 491 - 200) / 10.0f;
    fill_x();
}

static void prep_ties() {
    zero_all();
    fill_x();
}

static void prep_nan_all() {
    zero_all();
    fill_x();
    resident[0] = 0ull;
    for (int i = 0; i < kWin * 1024; ++i) lg[i] = NAN;
}

static void prep_nan_mixed() {
    zero_all();
    fill_x();
    resident[1] = 0ull;
    for (int t = 0; t < 2; ++t)
        for (int i = 0; i < 1024; i += 3) lg[t * 1024 + i] = NAN;
}

static void launch_mode(int mode, int T, int k, unsigned seq, int dim) {
    if (mode <= 1) {
        route_publish(lg, bias, N, k, T, 1.25f, resident, xbuf, dim,
                      results[mode].ids, results[mode].weight, results[mode].plan,
                      &results[mode].request, seq, nullptr, alt, 2, 2, 1, 0, alt, 1, mode == 1);
    } else if (T == 2) {
        route_publish_variant<2>(lg, bias, N, k, 1.25f, resident, xbuf, dim,
                                 results[mode].ids, results[mode].weight, results[mode].plan,
                                 &results[mode].request, seq, nullptr, alt, 2, 2, 1, 0, alt, 1, mode - 2);
    } else {
        route_publish_variant<1>(lg, bias, N, k, 1.25f, resident, xbuf, dim,
                                 results[mode].ids, results[mode].weight, results[mode].plan,
                                 &results[mode].request, seq, nullptr, alt, 2, 2, 1, 0, alt, 1, mode - 2);
    }
}

static void check_case(int T, int k, int dim, const int* expect_ids, int expect_cpu_mask, int expect_bad) {
    const unsigned seq = 31u + unsigned(seq_counter++);
    for (int mode = 0; mode < M; ++mode) {
        std::memset(&results[mode], 0xa5, sizeof(Output));
        std::memset(fences, 0, sizeof(fences));
        launches = 0;
        for (int i = 0; i < 4; ++i) {
            launch_blocks[i] = -1;
            launch_threads[i] = -1;
        }
        g_router_bad = 0;
        launch_mode(mode, T, k, seq, dim);
        if (mode == 0) {
            assert(launches == 2);
            assert(launch_blocks[0] == T && launch_threads[0] == 512);
            assert(launch_blocks[1] == 1 && launch_threads[1] == 1);
            assert(fences[0] == 2);
            for (int i = 1; i < kMaxThreads; ++i) assert(fences[i] == 0);
        } else {
            assert(launches == 1);
            assert(launch_blocks[0] == 1 && launch_threads[0] == 512);
        }
        assert(g_router_bad == expect_bad);
        const Req& r = results[mode].request;
        assert(r.seq == seq && r.T == T && r.na[0] == 2 && r.na[1] == 1);
        bool row_cpu[2] = {false, false};
        int cpu_mask = 0;
        for (int t = 0; t < T; ++t) {
            bool transfer = false;
            for (int i = 0; i < k; ++i) {
                const int id = results[mode].ids[t * kPicks + i];
                assert(id >= 0 && id < N);
                if (expect_ids != nullptr) assert(id == expect_ids[t * kPicks + i]);
                assert(r.ids[t][i] == id);
                assert(fbits(results[mode].weight[t * kPicks + i]) == fbits(r.w[t][i]));
                assert(results[mode].plan[t * kPicks + i] == resident[id]);
                if (!resident[id]) transfer = true;
            }
            row_cpu[t] = transfer;
            if (transfer) {
                cpu_mask |= 1 << t;
                assert(!std::memcmp(r.x[t], xbuf + t * dim, dim * sizeof(float)));
                const unsigned char* tail = (const unsigned char*) r.x[t] + dim * sizeof(float);
                for (int b = 0; b < (kMaxDim - dim) * 4; ++b) assert(tail[b] == 0xa5);
            } else {
                const unsigned char* xb = (const unsigned char*) r.x[t];
                for (int b = 0; b < kMaxDim * 4; ++b) assert(xb[b] == 0xa5);
            }
        }
        const unsigned char* unused = (const unsigned char*) r.x[T];
        for (int b = 0; b < kMaxDim * 4; ++b) assert(unused[b] == 0xa5);
        if (expect_cpu_mask >= 0) assert(cpu_mask == expect_cpu_mask);
        if (mode > 0) {
            const int width = 512 / T;
            assert(fences[0] == 3);
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < width; ++i) {
                    if (t == 0 && i == 0) continue;
                    assert(fences[t * width + i] == ((row_cpu[t] || i == 0) ? 1 : 0));
                }
            assert(!std::memcmp(&results[0], &results[mode], sizeof(Output)));
        }
    }
}

int main() {
    assert((((uintptr_t) xbuf) & 15u) == 0);
    assert((((uintptr_t) &results[0].request.x[0][0]) & 15u) == 0);
    assert((((uintptr_t) (xbuf + 5119)) & 15u) != 0);
    assert((((uintptr_t) (xbuf + 5118)) & 15u) == 8);
    assert((((uintptr_t) (xbuf + 5118)) & 7u) == 0);
    for (int T : {2, 1}) {
        for (int pattern = 0; pattern < 3; ++pattern) {
            prep_random(T, pattern);
            check_case(T, 5, D, nullptr, -1, 0);
        }
        for (int cpu_rows = 0; cpu_rows <= (T == 2 ? 2 : 1); ++cpu_rows) {
            prep_forced(T, cpu_rows);
            int ids[2 * kPicks] = {};
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < 5; ++i) ids[t * kPicks + i] = t * 5 + i;
            const int mask = (cpu_rows >= 1 ? 1 : 0) | (T == 2 && cpu_rows >= 2 ? 2 : 0);
            check_case(T, 5, D, ids, mask, 0);
        }
        prep_forced(T, T == 2 ? 2 : 1);
        {
            int ids[2 * kPicks] = {};
            for (int t = 0; t < T; ++t) ids[t * kPicks] = t * 5;
            check_case(T, 1, D, ids, T == 2 ? 3 : 1, 0);
            check_case(T, 8, D, nullptr, T == 2 ? 3 : 1, 0);
        }
        prep_ties();
        {
            int ids[2 * kPicks] = {};
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < 5; ++i) ids[t * kPicks + i] = i;
            check_case(T, 5, D, ids, 0, 0);
        }
        prep_nan_all();
        check_case(T, 5, D, nullptr, T == 2 ? 3 : 1, 1);
        prep_nan_mixed();
        {
            const int pick5[5] = {1, 2, 4, 5, 7};
            int ids[2 * kPicks] = {};
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < 5; ++i) ids[t * kPicks + i] = pick5[i];
            check_case(T, 5, D, ids, T == 2 ? 3 : 1, 0);
        }
        for (int dim : {5119, 5118}) {
            prep_forced(T, T == 2 ? 2 : 1);
            int ids[2 * kPicks] = {};
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < 5; ++i) ids[t * kPicks + i] = t * 5 + i;
            check_case(T, 5, dim, ids, T == 2 ? 3 : 1, 0);
        }
        std::printf("T=%d sweep replay ok\n", T);
    }
    return 0;
}
"""


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which(CXX), "requires Linux ucontext and C++17")
class Publish17Test(unittest.TestCase):
    def test_emitted_parity(self):
        program = host_program()
        self.assertIn("route_publish_kernel_1024", program)
        self.assertIn("__launch_bounds__(1024) route_publish_kernel_1024", publisher.source())
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "publish17-replay"
            flags = ["-fsanitize=undefined", "-fno-sanitize-recover=all"] if os.getenv("UBSAN") else []
            subprocess.run([CXX, "-std=c++17", "-O2", *flags, "-x", "c++", "-", "-o", str(exe)],
                           input=program, text=True, check=True)
            subprocess.run([str(exe)], check=True, timeout=100)

    def test_emitted_source_keeps_fences_and_is_standalone(self):
        src = publisher.source()
        self.assertNotIn('#include "', src)
        self.assertNotIn("#include <cuda_runtime.h>", src)
        self.assertIn("#include <hip/hip_runtime.h>", src)
        wide = extract(src, "template<int InlineRows>\n__global__ void __launch_bounds__(1024) route_publish_kernel_1024(")
        self.assertIn("__launch_bounds__(1024)", wide)
        self.assertIn("nt = 512", wide)
        self.assertIn("if (sm.on_cpu || tid == 0) __threadfence_system();", wide)
        self.assertIn("__syncthreads();\n        if (threadIdx.x == 0) publish_request(req, InlineRows, seq, na0, na1);", wide)
        self.assertIn("__threadfence_system();\n    req->na[0] = na0;", src)
        self.assertIn("*(volatile unsigned*) &req->seq = seq;", src)
        dispatch = extract(src, "void route_publish_wide(const float* logits")
        self.assertIn("route_publish_kernel_1024<2>", dispatch)
        self.assertIn("strata_ds4_launch(kernel, 1, 1024, 0, s,", dispatch)

    def test_vector_sweep_parity(self):
        program = sweep_host_program()
        self.assertIn("route_publish_kernel_v4lead", program)
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "publish17-sweep-replay"
            flags = ["-fsanitize=undefined", "-fno-sanitize-recover=all"] if os.getenv("UBSAN") else []
            subprocess.run([CXX, "-std=c++17", "-O2", *flags, "-x", "c++", "-", "-o", str(exe)],
                           input=program, text=True, check=True)
            run = subprocess.run([str(exe)], text=True, capture_output=True, check=True, timeout=100)
        self.assertIn("T=2 sweep replay ok", run.stdout)
        self.assertIn("T=1 sweep replay ok", run.stdout)

    def test_vector_sweep_source_variants_keep_fences_and_tail_guards(self):
        src = publisher.sweep_source()
        self.assertNotIn('#include "', src)
        self.assertNotIn("#include <cuda_runtime.h>", src)
        self.assertIn("#include <hip/hip_runtime.h>", src)
        self.assertNotIn("route_publish_kernel_1024", src)
        self.assertIn("__threadfence_system();\n    req->na[0] = na0;", src)
        self.assertIn("*(volatile unsigned*) &req->seq = seq;", src)
        self.assertIn("static_assert(offsetof(Req, x) % 16 == 0", src)
        for label, name, x_width, leader in publisher.SWEEP_VARIANTS:
            kernel = extract(
                src,
                "template<int InlineRows>\n__global__ void __launch_bounds__(512) %s(" % name,
            )
            self.assertIn("nt = 512 / rows;", kernel)
            self.assertIn("if (sm.on_cpu || tid == 0) __threadfence_system();", kernel)
            self.assertIn("__syncthreads();\n        if (threadIdx.x == 0) publish_request(req, InlineRows, seq, na0, na1);", kernel)
            self.assertIn("route_fallback_pick(pick, r, n)", kernel)
            if x_width == 4:
                self.assertIn("((float4*) dst)[i] = ((const float4*) src)[i];", kernel)
                self.assertIn("& 15u", kernel)
                self.assertIn("for (int i = nv + tid; i < dim; i += nt) dst[i] = src[i];", kernel)
            elif x_width == 2:
                self.assertIn("((float2*) dst)[i] = ((const float2*) src)[i];", kernel)
                self.assertIn("& 7u", kernel)
                self.assertIn("for (int i = nv + tid; i < dim; i += nt) dst[i] = src[i];", kernel)
            else:
                self.assertIn("for (int i = tid; i < dim; i += nt) req->x[t][i] = x[(size_t) t * dim + i];", kernel)
            if leader:
                self.assertIn("__shfl_xor_sync(0xffffffffu, b, o)", kernel)
                self.assertIn("if (tid < 32)", kernel)
                self.assertNotIn("for (int q = 0; q < nt / 32; ++q)", kernel)
            else:
                self.assertIn("for (int q = 0; q < nt / 32; ++q)", kernel)
        dispatch = extract(src, "template<int InlineRows>\nvoid route_publish_variant(")
        for _, name, _, _ in publisher.SWEEP_VARIANTS:
            self.assertIn(name, dispatch)
        self.assertIn("strata_ds4_launch(kernel, 1, 512, 0, s,", dispatch)
        self.assertIn("resident-only", src)
        self.assertIn("cpu-1row", src)
        self.assertIn("cpu-2rows", src)
        self.assertIn("scenario=", src)

    def test_cli_emits_default_and_vector_sweep(self):
        with tempfile.TemporaryDirectory() as d:
            default_path = Path(d) / "default.cpp"
            sweep_path = Path(d) / "sweep.cpp"
            self.assertEqual(publisher.main(["--emit", str(default_path)]), 0)
            self.assertEqual(publisher.main(["--vector-sweep", "--emit", str(sweep_path)]), 0)
            self.assertEqual(default_path.read_text(encoding="utf-8"), publisher.source())
            self.assertEqual(sweep_path.read_text(encoding="utf-8"), publisher.sweep_source())
            self.assertNotIn("route_publish_kernel_v4", default_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
