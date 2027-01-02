#!/usr/bin/env python3
r"""MI50 exact gate/up expansion and first gather. No model or BLAS required.

python3 -B tools/mi50_moe17m.py --host-test --emit /tmp/moe17m.cu
hipcc -std=c++17 -O3 -x hip --offload-arch=gfx906 -DSTRATA_USE_HIP=1 \
 -DSTRATA_EXPERIMENTAL_GFX906=1 -Iengine/include/strata/hip_compat -Iengine/include \
 -Iengine/src/dsv41_mi50 -Iengine/third_party/ggml /tmp/moe17m.cu -o /tmp/moe17m
for i in 0 1 2 3; do DS4_MI50_F16_ROWS=0 DS4_MI50_MOE17M=2 timeout 60s /tmp/moe17m "$i" || exit 1; done
"""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

from mi50_att17 import SRC, part


def source(gpu):
    import test_mi50_f16_rows as base
    cu = (SRC / "ds4_iq.cu").read_text(encoding="utf-8")
    h = (SRC / "ds4_iq.cuh").read_text(encoding="utf-8")
    mi = (SRC / "ds4_iq_hip_mi50.inc").read_text(encoding="utf-8")
    host = base.PRELUDE.replace("char gcnArchName[32];", "char gcnArchName[32]; int warpSize=64;")
    return "\n".join((
        GPU_HEADER if gpu else host + CPU_HEADER,
        part(h, "constexpr int kQ5_K =", "/// The trellis types"),
        part(mi, "namespace mi50_iq {", "static int mode()"), "}",
        part(cu, "template <int T>\nstruct Ty;", "// the type's codebook"),
        part(cu, "// the type's codebook", "__device__ __forceinline__ uint32_t ld2(") if gpu else base.STAGE,
        part(cu, "__device__ __forceinline__ uint32_t ld2(", "// 4 grid bytes"),
        part(cu, "__device__ __forceinline__ int q3k_scale(", "// (q4k_scale from"),
        part(cu, "template <int T>\n__device__ __forceinline__ void deq8(", "// ----"),
        part(cu, "template <int T>\n__global__ void __launch_bounds__(kThreads) f16_rows_kernel",
             "__global__ void __launch_bounds__(kThreads) swiglu_f16_kernel"),
        part(cu, "static unsigned grid_for(long long items) {", "bool f16_rows_ok("),
        SWITCH,
        part(cu, "bool f16_rows(int type, const uint8_t* w,", "void swiglu_f16("),
        (SRC / "ds4_moe17m.inc").read_text(encoding="utf-8"),
        DATA, GPU if gpu else CPU,
    ))


GPU_HEADER = r"""
#include "ds4_launch.h"
#include <cuda_fp16.h>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
constexpr int kThreads=256;
__device__ uint32_t iq1_codes(uint32_t, bool);
__device__ uint16_t iq1m_d(const uint8_t*);
"""

CPU_HEADER = r"""
#include <algorithm>
#include <cstdio>
using cudaStream_t = void*;
int error=0, launches=0;
int cudaGetLastError(){return error;}
template<class K,class... Args>
void strata_ds4_launch(K kernel,int blocks,int threads,int,void*,Args... args) {
    ++launches; blockDim.x=threads;gridDim.x=blocks;
    if(error)return;
    for(blockIdx.x=0;blockIdx.x<blocks;++blockIdx.x)
        for(threadIdx.x=0;threadIdx.x<threads;++threadIdx.x)kernel(args...);
}
"""

# Instantiate only the three IQ2 types under test.
SWITCH = r"""
#define DS4_IQ_SWITCH(t,F) switch(t){case kIQ2_XXS:F(kIQ2_XXS);break; \
    case kIQ2_XS:F(kIQ2_XS);break;case kIQ2_S:F(kIQ2_S);break;default:return false;}
"""

DATA = r"""
constexpr int D=5120, FF=2304, N=D*FF, pad=32, XR=3072, cap=1024;
static int block_bytes(int t){return t==kIQ2_XXS?66:t==kIQ2_XS?74:82;}
struct Data {
    std::vector<uint8_t> weights;
    std::vector<uint16_t> x;
    std::vector<int> idx;
    size_t off;
    Data(int t,unsigned seed):x(D*XR),idx(cap) {
        const int stride=block_bytes(t);
        const size_t bytes=N/256*stride;
        off=bytes+34;weights.resize(off+bytes);
        std::mt19937 rng(seed);
        for(auto& v:weights)v=uint8_t(rng());
        for(size_t base:{size_t(0),off})
            for(size_t i=base;i<base+bytes;i+=stride){
                const unsigned k=(i-base)/stride;
                uint16_t scale=uint16_t(rng()&0xfbff);
                if(k%37==0)scale=0x8000;
                if(k%37==1)scale=1;
                if(k%37==2)scale=0x7bff;
                std::memcpy(&weights[i],&scale,2);
            }
        for(auto& v:x)v=uint16_t(rng());
        for(auto& i:idx)i=int(rng()%XR);
        idx[0]=idx[2]=XR-1;idx[1]=0;
    }
};
static bool baseline(int t,const uint8_t* a,const uint8_t* b,uint16_t* w,
                     const uint16_t* x,const int* idx,int n,uint16_t* y){
    if(!f16_rows(t,a,D,FF,w,D,nullptr)||!f16_rows(t,b,D,FF,w+N,D,nullptr))return false;
    gather_f16(x,D,idx,n,D,y,nullptr);return true;
}
"""

CPU = r"""
int main(int argc,char** argv){
    assert(argc==2);
    int mode=std::atoi(argv[1]);
    for(int t:{kIQ2_XXS,kIQ2_XS,kIQ2_S}){
        bool enabled=mode==2||(mode==1 && t==kIQ2_XXS);
        device=0;
        assert(moe17m::enabled(t,D,FF,24)==enabled);
        for(int d:{-1,1,2}){device=d;assert(!moe17m::enabled(t,D,FF,24));}
        device=0;
        for(int n:{0,23,1025})assert(!moe17m::enabled(t,D,FF,n));
        assert(!moe17m::enabled(t,FF,D,24) && !moe17m::enabled(kQ3_K,D,FF,24));
        if(!enabled || mode!=2)continue;
        Data data(t,1214);
        const auto* a=data.weights.data();
        const auto* b=a+data.off;
        std::vector<uint16_t> w(2*N+2*pad,0xa55a), y(cap*D+2*pad,0xdead);
        auto ref=w, gathered=y;
        assert(baseline(t,a,b,ref.data()+pad,data.x.data(),data.idx.data(),cap,gathered.data()+pad));
        auto call=[&](int n,bool& ready){
            return f16_rows(t,a,b,D,FF,w.data()+pad,data.x.data(),data.idx.data(),n,y.data()+pad,ready,nullptr);
        };
        bool ready=false;
        for(int n:{25,1024}){
            launches=0;
            std::fill(w.begin()+pad,w.end()-pad,0xbeef);
            assert(call(n,ready)&&ready&&launches==1&&ref==w);
            assert(std::equal(y.begin(),y.begin()+pad+n*D,gathered.begin()));
            assert(std::all_of(y.begin()+pad+n*D,y.end(),[](auto u){return u==0xdead;}));
        }
        error=1;launches=0;
        assert(!call(25,ready)&&!ready&&launches==1);
        error=0;launches=0;device=2;
        assert(call(25,ready)&&!ready&&launches==2&&ref==w);
    }
}
"""

GPU = r"""
#define CHECK(op) do{auto rc=(op);if(rc!=hipSuccess){fprintf(stderr,"%s: %s\n",#op,hipGetErrorString(rc));return 2;}}while(0)
int main(int argc,char** argv){
    if(argc!=2||std::strlen(argv[1])!=1||*argv[1]<'0'||*argv[1]>'3')return 1;
    const int id=*argv[1]-'0';
    CHECK(hipSetDevice(id));
    hipEvent_t start,stop;CHECK(hipEventCreate(&start));CHECK(hipEventCreate(&stop));
    int checked=0;
    for(int t:{kIQ2_XXS,kIQ2_XS,kIQ2_S}){
        const size_t nw=(2*N+2*pad)*2,nx=XR*D*2,ny=(cap*D+2*pad)*2;
        uint8_t* a;uint16_t *x,*w,*y;int* idx;
        CHECK(hipMalloc(&a,2*N/256*block_bytes(t)+34));CHECK(hipMalloc(&x,nx));
        CHECK(hipMalloc(&w,nw));CHECK(hipMalloc(&y,ny));CHECK(hipMalloc(&idx,cap*4));
        for(unsigned seed:{1214u,17017u}){
            Data data(t,seed);
            CHECK(hipMemcpy(a,data.weights.data(),data.weights.size(),hipMemcpyHostToDevice));
            CHECK(hipMemcpy(x,data.x.data(),nx,hipMemcpyHostToDevice));
            CHECK(hipMemcpy(idx,data.idx.data(),cap*4,hipMemcpyHostToDevice));
            const auto launch=[&](int mode,int n){
                bool ready=false;
                bool ok=mode?f16_rows(t,a,a+data.off,D,FF,w+pad,x,idx,n,y+pad,ready,nullptr)&&ready:
                             baseline(t,a,a+data.off,w+pad,x,idx,n,y+pad);
                if(!ok){fprintf(stderr,"dispatch refused type=%d mode=%d\n",t,mode);std::exit(3);}
            };
            for(int n:{24,39,95,110,247,457,762,1024}){
                const size_t sy=(n*D+2*pad)*2;
                std::vector<uint16_t> ref((nw+sy)/2),got(ref.size());
                for(int mode:{0,1}){
                    auto& out=mode?got:ref;
                    CHECK(hipMemset(w,0xa5,nw));CHECK(hipMemset(y,0xa5,sy));
                    if(mode){CHECK(hipMemset(w+pad,0x5a,4*N));CHECK(hipMemset(y+pad,0x5a,n*D*2));}
                    launch(mode,n);CHECK(hipGetLastError());
                    CHECK(hipMemcpy(out.data(),w,nw,hipMemcpyDeviceToHost));
                    CHECK(hipMemcpy(out.data()+nw/2,y,sy,hipMemcpyDeviceToHost));
                }
                if(ref!=got){fprintf(stderr,"mismatch t=%d n=%d seed=%u at=%zu\n",t,n,seed,
                    (size_t)(std::mismatch(ref.begin(),ref.end(),got.begin()).first-ref.begin()));return 4;}
                for(size_t i=0;i<pad;i++)
                    if(got[i]!=0xa5a5||got[nw/2-pad+i]!=0xa5a5||got[nw/2+i]!=0xa5a5||got[got.size()-pad+i]!=0xa5a5)return 5;
                ++checked;
                if(seed==1214)continue;
                std::vector<float> times[2];
                for(int r=0;r<12;r++)for(int j=0;j<2;j++){
                    int mode=j^(r&1);
                    CHECK(hipEventRecord(start));
                    for(int i=0;i<16;i++)launch(mode,n);
                    CHECK(hipEventRecord(stop));CHECK(hipEventSynchronize(stop));CHECK(hipGetLastError());
                    float ms;CHECK(hipEventElapsedTime(&ms,start,stop));
                    if(!(ms>0 && std::isfinite(ms)))return 6;
                    if(r>=2)times[mode].push_back(ms*1000/16);
                }
                for(auto& a:times)std::sort(a.begin(),a.end());
                float base=.5f*(times[0][4]+times[0][5]), fused=.5f*(times[1][4]+times[1][5]);
                printf("gpu=%d type=%d n=%d base_us=%.3f fused_us=%.3f saving_pct=%+.2f\n",id,t,n,base,fused,100.f*(base-fused)/base);
                fflush(stdout);
            }
        }
        CHECK(hipFree(a));CHECK(hipFree(x));CHECK(hipFree(idx));CHECK(hipFree(w));CHECK(hipFree(y));
    }
    CHECK(hipEventDestroy(start));CHECK(hipEventDestroy(stop));
    printf("PASS moe17m gfx906 gpu=%d exact=%d/48\n",id,checked);
}
"""


def host_test():
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "check"
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O2", "-fno-strict-aliasing",
                        "-fsanitize=undefined", "-fno-sanitize-recover=all", "-I", SRC.parents[1] / "include",
                        "-x", "c++", "-", "-o", str(exe)], text=True, input=source(False), check=True, timeout=90)
        for mode, value in ((0, ""), (0, "01"), (1, "1"), (2, "2")):
            env = dict(os.environ, DS4_MI50_F16_ROWS="0", DS4_MI50_MOE17M=value)
            subprocess.run([exe, str(mode)], env=env, check=True, timeout=90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-test", action="store_true")
    parser.add_argument("--emit", type=Path)
    args = parser.parse_args()
    if args.host_test:
        host_test()
    if args.emit:
        args.emit.write_bytes(source(True).encode())
    if not args.host_test and not args.emit:
        parser.error("Use --host-test or --emit FILE")
