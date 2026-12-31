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
        get("template<int InlineRows>"),
        get("__global__ void publish_kernel("),
        get("void route_publish("),
        CHECK,
    ))


CPU = r"""
#include <cassert>
#include <cstdlib>
#include <cstdint>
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
struct Index { int x; } blockIdx, threadIdx, blockDim;
constexpr int kWin = 16, kPicks = 8, kMaxDim = 8192, kAhead = 24, kSigVals = 9;
static int g_router_bad;
static ucontext_t scheduler, lane[512];
static char stacks[512][16384];
static int fences[512], launches, done;
static std::function<void()> run;
static void entry() { run(); ++done; }
static void __syncthreads() {
    swapcontext(&lane[threadIdx.x], &scheduler);
}
static void __threadfence_system() { ++fences[threadIdx.x]; }
template<class T> T __shfl_xor_sync(unsigned, T x, int offset) {
    static T value[512];
    value[threadIdx.x] = x;
    __syncthreads();
    T other = value[threadIdx.x ^ offset];
    __syncthreads();
    return other;
}
template<class F, class... A>
void strata_ds4_launch(F kernel, int blocks, int threads, int, cudaStream_t, A... args) {
    assert(threads == 1 || threads == 512);
    ++launches;
    run = [=] { kernel(args...); };
    blockDim.x = threads;
    for (blockIdx.x = 0; blockIdx.x < blocks; ++blockIdx.x) {
        for (int i = 0; i < threads; ++i) {
            getcontext(&lane[i]);
            lane[i].uc_stack.ss_sp = stacks[i];
            lane[i].uc_stack.ss_size = sizeof(stacks[i]);
            lane[i].uc_link = &scheduler;
            makecontext(&lane[i], entry, 0);
        }
        done = 0;
        for (int step = 0; !done; ++step) {
            assert(step < 512);
            for (int i = 0; i < threads; ++i) {
                threadIdx.x = step % 2 ? i : threads - 1 - i;
                swapcontext(&scheduler, &lane[threadIdx.x]);
            }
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

static void trial(int T, int n, int k, int mode, bool mailbox, unsigned seq) {
    for (int i = 0; i < n; ++i) {
        bias[i] = mode == 1 ? 0 : float(i % 5) * 0.001f;
        vl[i] = i == 371 ? 100.f : bias[i];
        bos[i] = i == 19 ? 100.f : bias[i];
        resident[i] = mode == 2 || (mode == 3 && i % 2) || (mode == 5 && i == 19) ? 0 : i+1;
    }
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < n; ++i) {
            lg[t*1024+i] = mode == 1 ? 0 : mode == 4 ? NAN : ((i*257 + 73*t) % 491 - 200) / 10.f;
        }
        for (int i = 0; i < D; ++i) x[t*D+i] = float(t*D+i+1);
    }
    const bool fused = mailbox && seq && T <= 2 && n == 384;
    for (bool want : {false,true}) {
        Output& o = want ? actual : reference;
        std::memset(&o, 0xa5, sizeof(o));
        std::memset(fences, 0, sizeof(fences));
        launches = g_router_bad = 0;
        route_publish(lg,bias,n,k,T,1.25f,resident,x,D,o.ids,o.weight,o.plan,
                      mailbox? &o.request : nullptr,seq,nullptr,vl,(mode==3 || mode==5) ? 3u:0u,
                      2,1,0,bos,(mode==3 || mode==5) ? 2u:0u,want);
        assert(launches == (mailbox && !(fused && want) ? 2 : 1));
        assert(bool(g_router_bad) == (mode == 4));
        if (want && fused) assert(fences[0] == 3);
        if (!mailbox) continue;
        assert(o.request.seq==seq && o.request.T==T && o.request.na[0]==2 && o.request.na[1]==1);
        for (int t=0;t<T;++t) {
            bool cpu = false;
            for (int i=0;i<k;++i) {
                int id = o.ids[t*kPicks+i];
                assert(id >= 0 && id < n && o.request.ids[t][i] == id);
                if (mode == 1) assert(id == i);
                // Non-finite rows report g_router_bad. Only valid indices
                // and equality with the separate launch are required there.
                if (mode == 4) assert(std::isnan(o.weight[t*kPicks+i]));
                if ((mode == 3 || mode == 5) && i == 0 && t < 2) assert(id == (t ? 19 : 371));
                assert(o.plan[t*kPicks+i] == resident[id]);
                cpu |= !resident[id];
            }
            if (want && fused) {
                const int width = 512 / T;
                for (int i = 0; i < width; ++i) {
                    if (i || t) assert(fences[t*width+i] == (cpu || !i));
                }
            }
            if (cpu) assert(!std::memcmp(o.request.x[t], x+t*D, D*sizeof(float)));
            else for (int i=0;i<D*4;++i) assert(((unsigned char*)o.request.x[t])[i]==0xa5);
        }
    }
    assert(std::memcmp(&actual, &reference, sizeof(Output)) == 0);
}
int main() {
    for (int t : {1,2}) {
        for (int m=0;m<5;++m) trial(t,384,m==1?8:5,m,true,31);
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
