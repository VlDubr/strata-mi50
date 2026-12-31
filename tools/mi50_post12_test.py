#!/usr/bin/env python3
"""Exercise the actual combine dispatch and kernels on CPU without HIP."""
import os
from pathlib import Path
import subprocess
import tempfile

if __package__:
    from .mi50_post12 import source, SRC
else:
    from mi50_post12 import source, SRC


def harness():
    probe = source()
    gg = (SRC / "ds4_gguf.cu").read_text(encoding="utf-8")
    # The dynamic HIP reference emits an initial multiply, then four
    # v_fmac_f32 instructions. A host compiler can contract differently.
    reference = "a += comb[(size_t) t * 64 + j * hc + k] * r[(size_t) j * dim + e];"
    assert probe.count(reference) == 1
    probe = probe.replace(reference, "a = std::fma(comb[(size_t) t * 64 + j * hc + k], r[(size_t) j * dim + e], a);")
    return (HEADER + probe[probe.index("struct HCPost {"):probe.index("#define OK(e)")] +
            probe[probe.index("constexpr int D=5120"):probe.index("void step(")] +
            gg[gg.index("void launch_combine("):gg.index("__global__ void mx_wait_kernel")] + TEST)


HEADER = r"""
#include <cassert>
#include <cmath>
#include <cstddef>
#define __forceinline__ inline
#define __global__
#define __launch_bounds__(...)
#define __device__
using cudaStream_t = int;
struct dim3 { int x,y; dim3(int x=1,int y=1) : x(x),y(y) {} };
dim3 blockIdx, threadIdx, blockDim;
float __fadd_rn(float a, float b) { return a+b; }
float __fmul_rn(float a, float b) { return a*b; }
float __fmaf_rn(float a, float b, float c) { return std::fma(a,b,c); }
bool run, fused;
template<class F, class... A>
void strata_ds4_launch(F fn, dim3 grid, int threads, int shared, int stream, A... args) {
    assert(stream==1 && shared==0);
    fused = sizeof...(args)==2;
    if (fused) assert(threads==256 && grid.x==20 && (grid.y==1 || grid.y==2));
    if (!run) return;
    blockDim.x=threads;
    for(blockIdx.y=0;blockIdx.y<grid.y;++blockIdx.y)
        for(blockIdx.x=0;blockIdx.x<grid.x;++blockIdx.x)
            for(threadIdx.x=0;threadIdx.x<threads;++threadIdx.x) fn(args...);
}
"""

TEST = r"""
int main() {
    Device d{};
    Mailbox m{};
    HCPost dest{d.residual,d.post,d.comb,d.result};
    CombArgs c{d.plan,d.weight,d.part,m.cpu,S,m.flag,d.sh,d.tmp,D,5,D};
    for(int k: {4,5,6,8}) for(int dim: {4096,5120}) for(int T: {1,2,3})
        for(int p: {0,1,2,3,4,5,6}) {
            c.n_embd=dim; c.k=k;
            auto next=dest;
            if(p==2) next.residual=nullptr;
            if(p==3) next.post=nullptr;
            if(p==4) next.comb=nullptr;
            if(p==5) next.out=nullptr;
            if(p==6) next.out=d.residual;
            bool expected=false;
#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
            expected=k==5 && dim==D && T<=2 && p==1;
#endif
            fused=!expected;
            launch_combine(c,T,p?&next:nullptr,1);
            assert(fused==expected && next.applied==expected);
        }
    c.n_embd=D; c.k=5;
    run=true;
    std::mt19937 rng(1214);
    auto fill=[&](auto& a){for(float& v:a) v=std::uniform_real_distribution<float>(-5,5)(rng);};
    fill(d.weight); fill(d.sh); fill(d.residual); fill(d.post); fill(d.comb);
    const float poison=std::numeric_limits<float>::quiet_NaN();
    float reference[TMAX*C+32];
    for(int T: {1,2}) for(int mask=0;mask<32;++mask) {
        const int stride=T==1?D:S;
        fill(d.part); fill(m.cpu);
        for(int t=0;t<T;++t) {
            unsigned bits=(mask+17*t)%32;
            m.flag[t]=bits!=31;
            if(!m.flag[t]) std::fill_n(m.cpu+stride*t,D,poison);
            for(int j=0;j<8;++j) {
                int i=t*8+j;
                d.plan[i]=(bits>>j)&1;
                if(!d.plan[i]) std::fill_n(d.part+i*D,D,poison);
            }
        }
        c.cpu_stride=stride;
        c.cpu_flag=T==1 && mask==31 ? nullptr : m.flag;
        c.cpu_part=c.cpu_flag ? m.cpu : nullptr;
        c.sh_out=mask ? d.sh : nullptr;
        memset(reference,0xa5,sizeof(reference));
        memset(d.result,0xa5,sizeof(d.result));
        launch_combine(c,T,nullptr,1);
        strata_ds4_launch(hc_post_kernel,dim3(C/256,T),256,0,1,d.tmp,d.residual,d.post,d.comb,D,H,reference);
        std::fill_n(d.tmp,T*D,poison);
        launch_combine(c,T,&dest,1);
        if (!dest.applied)
            strata_ds4_launch(hc_post_kernel,dim3(C/256,T),256,0,1,d.tmp,d.residual,d.post,d.comb,D,H,d.result);
        assert(!memcmp(reference,d.result,sizeof(reference)));
        for(int i=0;i<T*C;++i) assert(std::isfinite(d.result[i]));
        if(dest.applied) for(int i=0;i<T*D;++i) assert(std::isnan(d.tmp[i]));
    }
    printf("fusion=%d exact=64 guards=168\n",int(dest.applied));
}
"""


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        binary = Path(work) / "post12"
        for flags in ([], ["-DSTRATA_USE_HIP", "-DSTRATA_EXPERIMENTAL_GFX906"]):
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                            "-fsanitize=undefined", "-fno-sanitize-recover=all", *flags,
                            "-x", "c++", "-", "-o", str(binary)], input=harness(), text=True, check=True)
            subprocess.run([str(binary)], check=True, timeout=30)
