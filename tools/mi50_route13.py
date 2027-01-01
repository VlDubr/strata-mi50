#!/usr/bin/env python3
"""Emit a standalone HIP test of the F32 decode router on MI50."""
import argparse
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"


def source():
    kernels = (SRC / "ds4_kernels.cu").read_text(encoding="utf-8")

    def part(text, start, end):
        a = text.index(start)
        return text[a:text.index(end, a)]

    return (HEAD + part(kernels, "__device__ __forceinline__ float warp_sum", "// block-wide sum")
            + part(kernels, "template<int Offset, bool Fast>", "// a warp a token: lane j")
            + part(kernels, "__global__ void __launch_bounds__(kThreads) gemv_f32_kernel", "#if defined(STRATA_USE_HIP)")
            + (SRC / "ds4_route13.inc").read_text(encoding="utf-8") + RUN)


HEAD = r"""
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>
constexpr int kWin = 16, kThreads = 256;
"""

RUN = r"""
#define OK(expr) do { hipError_t e=(expr); if (e!=hipSuccess) { \
    fprintf(stderr,"%s %s\n",#expr,hipGetErrorString(e)); exit(1); } } while(0)
constexpr int N=384,K=5120,S=1024,Pad=32;
struct Data {
    float w[N*K], x[2*K], y[Pad+2*S+Pad];
};
template<int NT, int U>
void launch(Data* d, int T) {
    if constexpr(NT==0)
        gemv_f32_kernel<<<dim3(N/8,T),256>>>(d->w,d->x,N,K,d->y+Pad,S);
    else if(T==1)
        mi50_gate_decode<1,NT,U><<<N/(NT/32),NT>>>(d->w,d->x,d->y+Pad);
    else
        mi50_gate_decode<2,NT,U><<<N/(NT/32),NT>>>(d->w,d->x,d->y+Pad);
}
struct Trial { const char* name; void (*f)(Data*,int); std::vector<float> us; };
#define G(n,u) {#n "-" #u,launch<n,u>,{}}
#define SET(n) G(n,2),G(n,4),G(n,5),G(n,8),G(n,10),G(n,20),G(n,40)
int main(int argc,char** argv){
    if(argc!=2) return 1;
    const int id=atoi(argv[1]);
    OK(hipSetDevice(id));
    hipDeviceProp_t prop{};
    OK(hipGetDeviceProperties(&prop,id));
    if(strncmp(prop.gcnArchName,"gfx906",6) || prop.warpSize!=64)return 1;
    printf("%s GPU%d, 9 x 128 calls, microseconds\n",prop.gcnArchName,id);
    auto h=new Data{};Data* d;
    OK(hipMalloc(&d,sizeof(Data)));
    std::mt19937 rng(1214);
    auto val=[&](){return std::uniform_real_distribution<float>(-1.f,1.f)(rng);};
    for(float& x:h->w)x=val();
    std::vector<float> ref(sizeof(h->y)/4),got(ref.size());
    std::vector<Trial> trials={{"reference",launch<0,0>,{}}, SET(64),SET(128),SET(256)};
    hipEvent_t a,b; OK(hipEventCreate(&a)); OK(hipEventCreate(&b));
    for(int T:{1,2}){
        for(int test=0;test<16;test++){
            for(float& x:h->x)x=val();
            OK(hipMemcpy(d,h,sizeof(Data),hipMemcpyHostToDevice));
            for(auto& c:trials){
                c.us.clear();
                OK(hipMemset(d->y,0xa5,sizeof(h->y)));
                c.f(d,T);OK(hipGetLastError());
                OK(hipMemcpy(got.data(),d->y,sizeof(h->y),hipMemcpyDeviceToHost));
                if(&c==trials.data())ref=got;
                for(int i=0;i<(int)ref.size();i++){
                    bool guard=i<Pad||i>=Pad+T*S||(i-Pad)%S>=N;
                    uint32_t bits;memcpy(&bits,&got[i],4);
                    if((guard?bits!=0xa5a5a5a5u:!std::isfinite(got[i]))||memcmp(&ref[i],&got[i],4)){
                        printf("mismatch T=%d test=%d %s offset=%d expected=%a got=%a\n",T,test,c.name,i,ref[i],got[i]);return 2;
                    }
                }
            }
        }
        for(int r=0;r<9;r++)for(int j=0;j<(int)trials.size();j++){
            auto& c=trials[(j+5*r)%trials.size()];
            OK(hipEventRecord(a));
            for(int z=0;z<128;z++)c.f(d,T);
            OK(hipEventRecord(b));OK(hipEventSynchronize(b));
            float ms;OK(hipEventElapsedTime(&ms,a,b));c.us.push_back(ms*1000/128);
        }
        for(auto& c:trials)std::sort(c.us.begin(),c.us.end());
        for(auto& c:trials)printf("%d %d %s %.4f %.4f %.4f %+.2f%% exact=%d\n",T,N,c.name,c.us[4],
            c.us.front(),c.us.back(),100*(c.us[4]/trials[0].us[4]-1),T*N*16);
        fflush(stdout);
    }
    OK(hipFree(d));delete h;
    printf("exact 32 guarded cases per mode\n");
}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", required=True, type=Path)
    parser.parse_args().emit.write_text(source(), encoding="utf-8")
