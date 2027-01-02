"""Replay the MI50 routing block on Linux with cooperative lanes.

Executes the actual kernel and its dispatch. All lanes hit the same barriers.
This checks data flow and synchronization points, not PCIe visibility on HIP.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"
CXX = os.getenv("CXX", "c++")


def program():
    cu = (SRC / "ds4_kernels.cu").read_text(encoding="utf-8")
    head = (SRC / "ds4_kernels.cuh").read_text(encoding="utf-8")

    def get(marker, source=cu, end="\n}"):
        i = source.index(marker)
        return source[i:source.index(end, i) + len(end)]

    return "\n".join((
        CPU, get("struct Req {", head, "\n};"),
        get("__device__ __forceinline__ int route_fallback_pick"),
        get("__device__ __forceinline__ void publish_request"),
        get("template<int InlineRows, bool Lead = false, class Copy = float, int Threads = 512>"),
        get("__global__ void publish_kernel("),
        get("void route_publish("),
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
static int fences[kMaxThreads], launches, done, shuffles;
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
    ++shuffles;
    value[threadIdx.x] = x;
    yield_warp();
    T other = value[threadIdx.x ^ offset];
    yield_warp();
    return other;
}
static int __float_as_int(float x) { int i; std::memcpy(&i,&x,4); return i; }
static float __int_as_float(int i) { float x; std::memcpy(&x,&i,4); return x; }
static int __shfl_xor(int x, int d, int width) {
    assert(width == 64);
    return __shfl_xor_sync(0xffffffffu, x, d);
}
static int __shfl(int x, int lane, int width) {
    assert(lane == 0 && width == 64);
    return __shfl_xor(x,threadIdx.x % width,width);
}
static int cpu_dpp(int x, int op, int rows, int banks, bool bound) {
    assert(rows == 15 && banks == 15 && !bound);
    assert(op==0xb1 || op==0x4e || op==0x141 || op==0x140);
    return __shfl_xor(x,op==0xb1 ? 1 : op==0x4e ? 2 : op==0x141 ? 7 : 15,64);
}
#define __builtin_amdgcn_mov_dpp cpu_dpp
static void entry() {
    run();
    wait_state[threadIdx.x] = 3;
}
template<class F, class... A>
void strata_ds4_launch(F kernel, int blocks, int threads, int, cudaStream_t, A... args) {
    assert(threads == 1 || threads == 512 || threads == 1024 || threads == 384 || threads == 768);
    assert(blocks >= 1 && blocks <= kWin);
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
            const int width = threads == 384 || threads == 768 ? 64 : 32;
            for (int w = 0; w * width < threads; ++w) {
                const int lanes = threads - w * width < width ? threads - w * width : width;
                int waiting = 0;
                for (int l = 0; l < lanes; ++l)
                    if (wait_state[w * width + l] == 2) ++waiting;
                if (waiting == lanes) {
                    for (int l = 0; l < lanes; ++l) wait_state[w * width + l] = 0;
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
constexpr int D = 5120;
struct Output {
    int ids[kWin*kPicks];
    float weight[kWin*kPicks];
    unsigned long long plan[kWin*kPicks];
    Req request;
};
static Output actual, reference;
static float lg[1024*kWin], x[kWin*D], bias[1024], vl[1024], bos[1024];
static unsigned long long resident[1024];

static void trial(int T, int n, int k, int mode, bool mailbox, unsigned seq, int dim=D) {
    for (int i = 0; i < n; ++i) {
        bias[i] = mode == 1 ? 0 : float(i % 5) * 0.001f;
        if (mode == 6) bias[i] = -FLT_MAX;
        if (mode == 7) bias[i] = -INFINITY;
        if (mode == 8) bias[i] = i%64 == 63 ? 1.0f : -0.0f;
        vl[i] = i == 371 ? 100.f : bias[i];
        bos[i] = i == 19 ? 100.f : bias[i];
        resident[i] = mode == 2 || (mode == 3 && i % 2) || (mode == 5 && i == 19) ? 0 : i+1;
    }
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < n; ++i) {
            lg[t*1024+i] = mode == 1 ? 0 : mode == 4 ? NAN : mode == 8 ? -0.0f : ((i*257 + 73*t) % 491 - 200) / 10.f;
        }
        for (int i = 0; i < D; ++i) x[t*D+i] = float(t*D+i+1);
    }
    const bool fused = mailbox && seq && T <= 2 && n == 384;
    for (int want : {0, 1, 2, 3}) {
        const bool wave = fused && want == 3 && k == 5;
        Output& o = want ? actual : reference;
        std::memset(&o, 0xa5, sizeof(o));
        std::memset(fences, 0, sizeof(fences));
        launches = g_router_bad = shuffles = 0;
        route_publish(lg,bias,n,k,T,1.25f,resident,x,dim,o.ids,o.weight,o.plan,
                      mailbox? &o.request : nullptr,seq,nullptr,vl,(mode==3 || mode==5) ? 3u:0u,
                      2,1,0,bos,(mode==3 || mode==5) ? 2u:0u,want);
        assert(launches == (mailbox && !(fused && want) ? 2 : 1));
        // Five XOR rounds on value/index per pick, plus one warp per row in mode 2.
        const int lanes = fused && want ? 512 : T * 512;
        assert(launch_threads[0] == (wave ? T*384 : 512));
        if (wave) assert(shuffles == T*64*(12*k + (mode == 4 || mode == 7)));
        else assert(shuffles == 10 * k * (lanes + (fused && want >= 2 ? T * 32 : 0)));
        assert(bool(g_router_bad) == (mode == 4 || mode == 7));
        if (want && fused) assert(fences[0] == 3);
        if (want) assert(std::memcmp(&actual, &reference, sizeof(Output)) == 0);
        if (!mailbox) continue;
        assert(o.request.seq==seq && o.request.T==T && o.request.na[0]==2 && o.request.na[1]==1);
        for (int t=0;t<T;++t) {
            bool cpu = false;
            for (int i=0;i<k;++i) {
                int id = o.ids[t*kPicks+i];
                assert(id >= 0 && id < n && o.request.ids[t][i] == id);
                if (mode == 1) assert(id == i);
                if (mode == 6 || mode == 7) assert(id == 0);
                if (mode == 8) assert(id == 63 + 64*i);
                // Non-finite rows report g_router_bad. Only valid indices
                // and equality with the separate launch are required there.
                if (mode == 4) assert(std::isnan(o.weight[t*kPicks+i]));
                if ((mode == 3 || mode == 5) && i == 0 && t < 2) assert(id == (t ? 19 : 371));
                assert(o.plan[t*kPicks+i] == resident[id]);
                cpu |= !resident[id];
            }
            if (want && fused) {
                const int width = wave ? 384 : 512 / T;
                for (int i = 0; i < width; ++i) {
                    if (i || t) assert(fences[t*width+i] == (cpu || !i));
                }
            }
            if (cpu) assert(!std::memcmp(o.request.x[t], x+t*dim, dim*sizeof(float)));
            else for (int i=0;i<D*4;++i) assert(((unsigned char*)o.request.x[t])[i]==0xa5);
        }
    }
}
int main() {
    for (int t : {1,2}) {
        for (int m=0;m<5;++m) trial(t,384,m==1?8:5,m,true,31);
        for (int m : {5,6,7,8}) trial(t,384,5,m,true,31);
        for (int dim : {1,5118,5119}) trial(t,384,5,2,true,31,dim);
        trial(t,384,1,2,true,0xffffffffu);
        trial(t,384,5,0,false,0);
        trial(t,384,5,2,true,0);
    }
    trial(2,384,1,5,true,7);
    trial(3,384,5,3,true,7);
    trial(2,1024,5,2,true,7);
}
"""


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which(CXX), "requires Linux ucontext and C++17")
class PublishTest(unittest.TestCase):
    def test_mailbox(self):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "publish"
            flags = ["-fsanitize=undefined", "-fno-sanitize-recover=all"] if os.getenv("UBSAN") else []
            subprocess.run([CXX, "-std=c++17", "-O2", *flags, "-x", "c++", "-", "-o", str(exe)],
                           input=program(), text=True, check=True)
            subprocess.run([exe], check=True, timeout=100)


if __name__ == "__main__":
    unittest.main()
