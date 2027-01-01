#!/usr/bin/env python3
"""Emit a HIP comparison of packed and staged sparse prompt attention on MI50."""
import argparse
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"


def source(large=False):
    kernels = (SRC / "ds4_kernels.cu").read_text(encoding="utf-8")
    header = (SRC / "ds4_kernels.cuh").read_text(encoding="utf-8")
    numbers = (SRC / "ds4_numerics.cuh").read_text(encoding="utf-8")

    def part(text, start, end):
        a = text.index(start)
        return text[a:text.index(end, a)]

    return (HEAD + part((SRC / "ds4_launch.h").read_text(encoding="utf-8"), "template <class... KA", "// (the Metal")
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
            + part(kernels, "static void mi50_prompt_attn_launch(", "\n#endif")
            + ("\n#define LARGE_SLAB 1\n" if large else "\n#define LARGE_SLAB 0\n") + RUN)


HEAD = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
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
int cdiv(int x, int y){return (x+y-1)/y;}
"""

RUN = r"""
#define OK(expr) do { hipError_t e=(expr); if (e!=hipSuccess) { \
    fprintf(stderr,"%s %s\n",#expr,hipGetErrorString(e)); exit(1); } } while(0)
constexpr int D=512,H=64,B=LARGE_SLAB?768:256,W=128,Cap=512,Pad=32,K=LARGE_SLAB?16384:65536;
struct Data {
    float q[B*H*D], sink[H];
    uint16_t w[(W+768+B)*D];
    uint8_t packed[K*kv_row_bytes(kKvFp4,D)];
    int sel[768*Cap];
    uint16_t kv[kWin*Cap*D];
    float y[Pad+B*H*D+Pad];
};
static_assert(sizeof(Data)<(LARGE_SLAB?216:140)*1024*1024);
template<bool Stage>
void launch(Data* d, AttnRows ar, int T, int first) {
    constexpr float scale=0.04419417382415922f;
    const int* ids=d->sel+first*Cap;
    ar.t0+=first;
    if constexpr(Stage){
        AttnScratch scratch{d->kv,kWin,Cap};
        mi50_prompt_attn_launch(d->q,d->w,ar.R?d->packed:nullptr,ar.R?ids:nullptr,
                                Cap,ar,d->sink,T,scale,d->y+Pad,nullptr,&scratch);
    }else{
        sparse_attn_packed_kernel<8><<<dim3(H/8,T),256>>>(d->q,d->w,d->packed,ids,Cap,ar,d->sink,H,scale,d->y+Pad);
    }
}
struct Trial { const char* name; void (*f)(Data*,AttnRows,int,int); std::vector<float> us; };
int main(int argc,char** argv){
    if(argc!=2) return 1;
    const int id=atoi(argv[1]);
    OK(hipSetDevice(id));
    hipDeviceProp_t prop{};
    OK(hipGetDeviceProperties(&prop,id));
    if(strncmp(prop.gcnArchName,"gfx906",6) || prop.warpSize!=64)return 1;
    printf("%s GPU%d, 5 x 2 chunks, microseconds per chunk, slab=%d bytes=%zu\n",prop.gcnArchName,id,B,sizeof(Data));
    auto h=new Data{};Data* d;
    OK(hipMalloc(&d,sizeof(Data)));
    std::mt19937 rng(1214);
    auto val=[&](){return std::uniform_real_distribution<float>(-1.f,1.f)(rng);};
    auto bf=[&](){float x=val();uint32_t u;memcpy(&u,&x,4);return (uint16_t)(u>>16);};
    for(float& x:h->q)x=val();
    for(float& x:h->sink)x=val()*4;
    for(auto& x:h->w)x=bf();
    for(size_t i=0;i<sizeof(h->packed);i++)h->packed[i]=i%288<256?(rng()&255):(rng()%57);
    OK(hipMemcpy(d,h,sizeof(Data),hipMemcpyHostToDevice));
    std::vector<float> ref(sizeof(h->y)/4),got(ref.size());
    std::vector<Trial> trials={{"packed8",launch<false>,{}},{"stage24",launch<true>,{}}};
    hipEvent_t a,b; OK(hipEventCreate(&a)); OK(hipEventCreate(&b));
    struct Shape {int p0,t0,T,R; bool measure;};
    // T=16 exercises the tail in isolation. Production only dispatches at T>16.
    const Shape shapes[]={{0,0,1,1,false},{0,0,17,2,false},{23,7,31,1,false},{96,9,47,2,false},
        {0,688,33,2,false},{1007,6,36,2,false},{261600,0,19,2,false},{8192,0,16,0,false},
        {493,2,35,1,false},{1007,0,33,2,false},{96,0,33,0,false},{0,510,257,1,false},
        {0,0,768,1,true},{0,0,768,2,true},{768,0,768,2,true},{8192,0,768,1,true},
        {14000,0,768,2,true},{5120,0,768,0,true},{12800,0,16,1,true},{8192,0,17,2,true},
        {16000,1,753,1,true},{65536,0,767,2,true},{130048,0,753,2,true}};
    for(auto shape:shapes){
        const auto [p0,t0,T,R,measure]=shape;
        AttnRows ar{};ar.gen=1;ar.p0=p0;ar.t0=t0;ar.win=W;ar.R=R;ar.kcap=Cap;
        std::fill_n(h->sel,768*Cap,-1);
        for(int t=0;t<T;t++){
            const int nk=R?(p0+t0+t+1)/R:0;
            for(int i=0;i<std::min(nk,Cap);++i)
                h->sel[t*Cap+i]=nk<=Cap?i:(i*137+t*17)%std::min(nk,K);
        }
        OK(hipMemcpy(d->sel,h->sel,sizeof(h->sel),hipMemcpyHostToDevice));
        // Use the same scratch and q/out buffers for each slab, like the engine.
        for(int first=0;first<T;first+=B)for(auto& c:trials){
            int n=std::min(T-first,B);
            c.us.clear();
            OK(hipMemset(d->y,0xa5,sizeof(h->y)));
            OK(hipMemset(d->kv,0xff,sizeof(h->kv)));
            c.f(d,ar,n,first);OK(hipGetLastError());
            OK(hipMemcpy(got.data(),d->y,sizeof(h->y),hipMemcpyDeviceToHost));
            if(&c==trials.data())ref=got;
            for(int i=0;i<(int)ref.size();i++){
                bool guard=i<Pad||i>=Pad+n*H*D;
                uint32_t bits;memcpy(&bits,&got[i],4);
                if((guard?bits!=0xa5a5a5a5u:!std::isfinite(got[i]))||memcmp(&ref[i],&got[i],4)){
                    printf("mismatch p0=%d t0=%d T=%d R=%d %s offset=%d expected=%a got=%a\n",
                           p0,t0+first,n,R,c.name,i,ref[i],got[i]);return 2;
                }
            }
        }
        if(!measure)continue;
        int limit=trials.size();
        for(int r=0;r<5;r++)for(int j=0;j<limit;j++){
            auto& c=trials[(j+3*r)%limit];
            OK(hipEventRecord(a));
            for(int z=0;z<2;z++)for(int first=0;first<T;first+=B)
                c.f(d,ar,std::min(T-first,B),first);
            OK(hipEventRecord(b));OK(hipEventSynchronize(b));
            float ms;OK(hipEventElapsedTime(&ms,a,b));c.us.push_back(ms*500);
        }
        for(auto& c:trials){
            std::sort(c.us.begin(),c.us.end());
            printf("%d %d %d %d %s %.4f %.4f %.4f %+.2f%% exact=%d\n",p0,t0,T,R,c.name,c.us[2],
                c.us.front(),c.us.back(),100*(c.us[2]/trials[0].us[2]-1),T*H*D);
        }
        fflush(stdout);
    }
    OK(hipFree(d));delete h;
    printf("exact %zu guarded cases per mode\n",sizeof(shapes)/sizeof(shapes[0]));
}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", required=True, type=Path)
    parser.add_argument("--large", action="store_true", help="use one 768-row slab (requires 216 MiB free)")
    args = parser.parse_args()
    args.emit.write_text(source(args.large), encoding="utf-8")
