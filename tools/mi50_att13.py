#!/usr/bin/env python3
"""Emit a standalone HIP test of contiguous BF16 decode attention on MI50."""
import argparse
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"


def source():
    kernels = (SRC / "ds4_kernels.cu").read_text(encoding="utf-8")
    header = (SRC / "ds4_kernels.cuh").read_text(encoding="utf-8")

    def part(text, start, end):
        a = text.index(start)
        return text[a:text.index(end, a)]

    return (HEAD + part(header, "struct AttnRows {", "void sparse_attn(")
            + part(kernels, "__device__ __forceinline__ float bf16f", "__device__ __forceinline__ uint16_t f2bf16")
            + part(kernels, "__device__ __forceinline__ float warp_sum", "// block-wide sum")
            + part(kernels, "template<int Offset, bool Fast>", "// a warp a token: lane j")
            + part(kernels, "constexpr int kAttTile =", "// --------")
            + (SRC / "ds4_att13.inc").read_text(encoding="utf-8") + RUN)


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
constexpr int D=512,H=64,B=2,W=144,Cap=512,Pad=32;
struct Data {
    float q[B*H*D], sink[H];
    uint16_t w[B*W*D], kv[B*Cap*D];
    float y[Pad+B*H*D+Pad];
};
template<int G, int Batch>
void launch(Data* d, AttnRows ar, int T, int ws) {
    constexpr float scale=0.04419417382415922f;
    dim3 grid(H,T);
    if constexpr(Batch==0)
        sparse_attn_kernel<true,G><<<grid,kThreads>>>(d->q,d->w,d->kv,nullptr,Cap,ar,d->sink,H,D,scale,d->y+Pad,ws);
    else mi50_att13::attention<G,Batch><<<grid,256>>>(d->q,d->w,d->kv,Cap,ar,d->sink,scale,d->y+Pad,ws);
}
struct Trial { const char* name; void (*f)(Data*,AttnRows,int,int); std::vector<float> us; };
#define S(g,b) {"split-" #g "-" #b,launch<g,b>,{}}
int main(int argc,char** argv){
    if(argc!=2) return 1;
    const int id=atoi(argv[1]);
    OK(hipSetDevice(id));
    hipDeviceProp_t prop{};
    OK(hipGetDeviceProperties(&prop,id));
    if(strncmp(prop.gcnArchName,"gfx906",6) || prop.warpSize!=64)return 1;
    printf("%s GPU%d, 7 x 24 calls, microseconds\n",prop.gcnArchName,id);
    auto h=new Data;Data* d;
    OK(hipMalloc(&d,sizeof(Data)));
    std::mt19937 rng(1214);
    auto val=[&](){return std::uniform_real_distribution<float>(-1.f,1.f)(rng);};
    auto bf=[&](){float x=val();uint32_t u;memcpy(&u,&x,4);return (uint16_t)(u>>16);};
    for(float& x:h->q)x=val();
    for(float& x:h->sink)x=val()*4;
    for(auto& x:h->kv)x=bf();
    for(auto& x:h->w)x=bf();
    OK(hipMemcpy(d,h,sizeof(Data),hipMemcpyHostToDevice));
    std::vector<float> ref(sizeof(h->y)/4),got(ref.size());
    std::vector<Trial> trials={{"reference",launch<0,0>,{}},{"pre8",launch<8,0>,{}},
        S(8,1),S(8,2),S(16,1),S(16,2),S(32,2)};
    hipEvent_t a,b; OK(hipEventCreate(&a)); OK(hipEventCreate(&b));
    for(int T:{1,2})for(int count:{1,2,31,32,33,36,63,64,65,95,96,127,128,129,160,191,192,193,256,320,384,639,640}){
        AttnRows ar{};
        const int ws=T==2 && (count%3) ? W:0;
        for(int t=0;t<T;t++){
            int n=(t && (count&1))?std::max(1,count-17):count;
            ar.win0[t]=1+t;
            ar.nwin[t]=std::min(n,128);
            if(count==95 || count==127 || count==65) ar.nwin[t]=n/2;
            ar.nsel[t]=n-ar.nwin[t];
        }
        const bool aligned=count%64==0;
        const size_t limit=trials.size();
        for(size_t ci=0;ci<limit;++ci){
            auto& c=trials[ci];
            c.us.clear();
            OK(hipMemset(d->y,0xa5,sizeof(h->y)));
            c.f(d,ar,T,ws);OK(hipGetLastError());
            OK(hipMemcpy(got.data(),d->y,sizeof(h->y),hipMemcpyDeviceToHost));
            if(&c==trials.data())ref=got;
            for(int i=0;i<(int)ref.size();i++){
                bool guard=i<Pad||i>=Pad+T*H*D;
                uint32_t bits;memcpy(&bits,&got[i],4);
                if((guard?bits!=0xa5a5a5a5u:!std::isfinite(got[i]))||memcmp(&ref[i],&got[i],4)){
                    printf("mismatch T=%d rows=%d %s offset=%d expected=%a got=%a\n",T,count,c.name,i,ref[i],got[i]);return 2;
                }
            }
        }
        if(!aligned && count!=36 && count!=129 && count!=160 && count!=191) continue;
        for(int r=0;r<7;r++)for(int j=0;j<(int)limit;j++){
            auto& c=trials[(j+5*r)%limit];
            OK(hipEventRecord(a));
            for(int z=0;z<24;z++)c.f(d,ar,T,ws);
            OK(hipEventRecord(b));OK(hipEventSynchronize(b));
            float ms;OK(hipEventElapsedTime(&ms,a,b));c.us.push_back(ms*1000/24);
        }
        for(size_t ci=0;ci<limit;++ci){
            auto& c=trials[ci];
            std::sort(c.us.begin(),c.us.end());
            printf("%d %d %s %.4f %.4f %.4f %+.2f%% exact=%d\n",T,count,c.name,c.us[3],
                c.us.front(),c.us.back(),100*(c.us[3]/trials[0].us[3]-1),T*H*D);
        }
        fflush(stdout);
    }
    OK(hipFree(d));delete h;
    printf("exact 46 guarded cases per mode\n");
}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", required=True, type=Path)
    parser.parse_args().emit.write_text(source(), encoding="utf-8")
