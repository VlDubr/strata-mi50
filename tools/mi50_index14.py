#!/usr/bin/env python3
"""Emit a gfx906 probe for the F32 indexer and stable top-k selection."""
import argparse
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"


def source():
    kernels = (SRC / "ds4_kernels.cu").read_text(encoding="utf-8")
    header = (SRC / "ds4_kernels.cuh").read_text(encoding="utf-8")

    launch = (SRC / "ds4_launch.h").read_text(encoding="utf-8")

    def part(text, start, end):
        a = text.index(start)
        return text[a:text.index(end, a)]

    return (HEAD + part(header, "constexpr int kKvBf16 =", "/// h[t]")
            + part(header, "struct Rows {", "/// The indexer's scores")
            + part(header, "struct KvPtrs {", "/// index_score over T conversations at once")
            + part(kernels, "__device__ __forceinline__ float bf16f", "__device__ __forceinline__ uint16_t f2bf16")
            + part(kernels, "__device__ __forceinline__ float e2m1_val14", "// --------")
            + part(kernels, "__device__ __forceinline__ void rows_at", "__global__ void block_max_kernel")
            + (SRC / "ds4_index14.inc").read_text(encoding="utf-8")
            + part(launch, "template <class... KA", "// (the Metal debug")
            + part(kernels, "int cdiv(int a,", "\n")
            + "\n" + part(kernels, "template<bool Multi>\nstatic void mi50_score14(", "\n#endif\n\nvoid index_score(")
            + "\n" + part(kernels, "void topk(", "\nvoid cand_blocks(") + RUN)


HEAD = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
constexpr int kWin = 16, kThreads = 256;
#ifndef STRATA_USE_HIP
#define STRATA_USE_HIP 1
#endif
#ifndef STRATA_EXPERIMENTAL_GFX906
#define STRATA_EXPERIMENTAL_GFX906 1
#endif
bool mi50_index14_enabled() {return true;}
bool mi50_index15_enabled() {return false;}
bool mi50_wave64() {return true;}
"""

RUN = r"""
#define OK(expr) do { hipError_t e=(expr); if (e!=hipSuccess) { \
    fprintf(stderr,"%s %s\n",#expr,hipGetErrorString(e)); exit(1); } } while(0)
constexpr int K=32, D=128, Cap=262144, Tokens=128, Pad=32, CS=2048, OS=2048+7;
constexpr int MaxScores=2*1024*1024+1024;
constexpr int Tmp=32768;
struct Data {
    float q[Tokens*K*D], w[Tokens*64];
    uint8_t keys[(Cap+23)*80];
    int cand[Tokens*CS];
    float scores[MaxScores+Pad*2];
    int out[Tokens*OS+Pad*2];
    float tmp[Tmp+2*Pad];
};
static_assert(sizeof(Data)<100*1024*1024);
struct Job {
    int T, n, stride;
    Rows r;
    int blk;
    bool multi, nullrow;
};
template<bool Current>
void run_score(Data* d, Job job) {
    auto [T,n,stride,lim,blk,multi,nullrow]=job;
    KvPtrs ptrs{};
    if(multi)for(int t=0;t<T;t++)ptrs.ptr[t]=nullrow&&t==1?nullptr:d->keys+t*80;
    const int* cd=blk>1?d->cand:nullptr;
    float* out=d->scores+Pad;
    if constexpr(!Current) {
        const dim3 grid((n+255)/256,T);
        int smem=(K*D+K)*4;
        if(multi) index_score_multi_kernel<128,kKvFp4p><<<grid,256,smem>>>(
            d->q,d->w,ptrs,K,n,cd,CS,blk,lim,out,stride);
        else index_score_kernel<128,kKvFp4p><<<grid,256,smem>>>(
            d->q,d->w,d->keys,K,n,cd,CS,blk,lim,out,stride);
    } else {
        if(multi) mi50_score14<true>(d->q,d->w,nullptr,ptrs,T,n,cd,CS,blk,lim,out,stride,nullptr);
        else mi50_score14<false>(d->q,d->w,d->keys,ptrs,T,n,cd,CS,blk,lim,out,stride,nullptr);
    }
}
template<int Current>
void run_pick(Data* d, Job job) {
    auto [T,n,stride,r,blk,multi,nullrow]=job;
    const int* cd=blk>1?d->cand:nullptr;
    if constexpr(!Current) topk_kernel<<<T,1024>>>(d->scores+Pad,stride,r,cd,CS,blk,d->out+Pad,OS);
    else if constexpr(Current==1) topk(d->scores+Pad,stride,T,r,cd,CS,blk,d->out+Pad,OS,nullptr);
    else decode_topk(d->scores+Pad,stride,T,r,cd,CS,blk,d->out+Pad,OS,d->tmp+Pad,Tmp,nullptr);
}
struct Trial {const char* name;void (*f)(Data*,Job);std::vector<float> times;};
int main(int argc,char** argv){
    if(argc!=2)return 1;
    const int id=atoi(argv[1]);
    if(setenv("DS4_MI50_LONG_TOPK","1",1))return 1;
    OK(hipSetDevice(id));
    hipDeviceProp_t prop{};
    OK(hipGetDeviceProperties(&prop,id));
    if(strncmp(prop.gcnArchName,"gfx906",6) || prop.warpSize!=64)return 1;
    printf("%s GPU%d, 5 rounds, microseconds, bytes=%zu\n",prop.gcnArchName,id,sizeof(Data));
    auto h=new Data{};
    Data* d;OK(hipMalloc(&d,sizeof(Data)));
    std::mt19937 rng(1214);
    auto val=[&](){return std::uniform_real_distribution<float>(-2.f,2.f)(rng);};
    for(float& x:h->q)x=val();
    for(float& x:h->w)x=val();
    for(int i=0;i<Cap+23;i++){
        auto* key=h->keys+80*i;
        for(int j=0;j<64;j++)key[j]=rng();
        for(int j=64;j<68;j++)key[j]=i%29==0?0:120+(rng()%12);
    }
    for(int t=0;t<Tokens;t++)for(int j=0;j<CS;j++)h->cand[t*CS+j]=(j*7+t*11)%CS;
    OK(hipMemcpy(d,h,sizeof(Data),hipMemcpyHostToDevice));
    std::vector<Trial> score={{"ref",run_score<false>,{}},{"index14",run_score<true>,{}}};
    std::vector<Trial> pick={{"ref",run_pick<0>,{}},{"index14",run_pick<1>,{}},{"long",run_pick<2>,{}}};
    hipEvent_t a,b; OK(hipEventCreate(&a)); OK(hipEventCreate(&b));
    int scored=0,picked=0,split=0;
    auto compare=[&](Job job,bool is_score,bool time){
        auto& trials=is_score?score:pick;
        const int T=job.T,n=job.n,k=job.r.gen?job.r.kcap:job.r.k[0];
        if(T*job.stride>MaxScores)return false;
        int len=(is_score?T*job.stride:T*OS)+2*Pad;
        uint32_t* dst=is_score?(uint32_t*)d->scores:(uint32_t*)d->out;
        std::vector<uint32_t> got(len),ref(len);
        for(auto& c:trials){
            c.times.clear();
            OK(hipMemset(dst,0xa5,len*4));
            bool check=c.f==run_pick<2>;
            if(check)OK(hipMemset(d->tmp,0xa5,sizeof(d->tmp)));
            c.f(d,job); OK(hipGetLastError());
            if(check){
                auto& r=job.r;
                const int* cd=job.blk>1?d->cand:nullptr;
                int span=mi50_long_span(d->scores+Pad,job.stride,T,r,cd,CS,job.blk,d->out+Pad,OS,d->tmp+Pad,Tmp);
                int pitch=span?512*((n+span-1)/span):0;
                if(span)split++;
                OK(hipMemcpy(h->tmp,d->tmp,sizeof(h->tmp),hipMemcpyDeviceToHost));
                for(int i=0;i<Tmp+2*Pad;i++){
                    int j=i-Pad;
                    bool touched=false;
                    if(j>=0 && j<2*T*pitch){
                        int t=j/(2*pitch);
                        int count=r.n[t]/span*r.k[t]+std::min(r.n[t]%span,r.k[t]);
                        touched=j%pitch<count;
                    }
                    uint32_t bits;std::memcpy(&bits,&h->tmp[i],4);
                    if(!touched && bits!=0xa5a5a5a5u){
                        printf("scratch mismatch T=%d n=%d i=%d span=%d\n",T,n,i,span);return false;
                    }
                }
            }
            OK(hipMemcpy(got.data(),dst,len*4,hipMemcpyDeviceToHost));
            if(&c==trials.data())ref=got;
            for(int i=0;i<len;i++){
                bool guard=i<Pad||i>=len-Pad;
                if(is_score&&!guard)guard=(i-Pad)%job.stride>=n;
                if(!is_score&&!guard){
                    int t=(i-Pad)/OS;
                    int count;
                    if(job.r.gen){
                        int nn=int((job.r.p0+t+1)/job.r.R);
                        if(job.r.gen==4) nn=(nn+job.r.blk-1)/job.r.blk;
                        count=std::min(k,nn);
                    } else count=std::min(job.r.n[t],job.r.k[t]);
                    guard=(i-Pad)%OS>=count;
                }
                if((guard?got[i]!=0xa5a5a5a5u:got[i]==0xa5a5a5a5u)||ref[i]!=got[i]){
                    printf("mismatch %s %s T=%d n=%d k=%d i=%d guard=%d ref=%08x got=%08x\n",
                        is_score?"score":"pick",c.name,T,n,k,i,guard,ref[i],got[i]);return false;
                }
            }
        }
        if(is_score)scored++;else picked++;
        if(!time)return true;
        const int repeats=(is_score&&(T*n>=64000))?2:(is_score||n>16384)?8:24;
        for(int r=0;r<5;r++)for(int j=0;j<(int)trials.size();j++){
            auto& c=trials[(j+r)%trials.size()];
            OK(hipEventRecord(a));
            for(int z=0;z<repeats;z++)c.f(d,job);
            OK(hipEventRecord(b));OK(hipEventSynchronize(b));
            float ms;OK(hipEventElapsedTime(&ms,a,b));c.times.push_back(ms*1000/repeats);
        }
        for(auto& c:trials)std::sort(c.times.begin(),c.times.end());
        for(auto& c:trials)printf("%s %d %d %d %d %s %.4f %.4f %.4f %+.2f%% exact=%d\n",
            is_score?"score":"pick",T,n,job.blk,repeats,c.name,c.times[2],c.times.front(),
            c.times.back(),100*(c.times[2]/trials[0].times[2]-1),len);
        fflush(stdout);
        return true;
    };
    for(int T:{1,2,64}){
        for(int n:{33,511,512,513,1024,1025,2048,4096,8191,16384,16385,32767,32768,32769,65536,65537,131072,131073,262144}){
            if(T*(n+3)>MaxScores)continue;
            Job j{T,n,n+3,{},1,T==2,false};
            if(T==64){j.r.gen=1;j.r.p0=2*n-T;j.r.R=2;j.r.kcap=512;}
            else for(int t=0;t<T;t++){j.r.n[t]=n-7*t;j.r.k[t]=std::min(n-7*t,512);}
            const bool bench=n==513||n==2048||n==4096||n==16384||n==32768||n==65536||n==262144;
            if(!compare(j,true,bench)||!compare(j,false,bench))return 2;
            if(n==16384){
                j.blk=8;
                if(T==64){j.r.gen=2;j.r.blk=8;j.r.ccap=CS;j.r.p0=105100;j.r.R=1;}
                else for(int t=0;t<T;t++){j.r.n[t]=17197-17000*t;j.r.k[t]=CS-2000*t;}
                if(T==2){j.r.use_cand_mask=1;j.r.cand_mask=1;}
                if(!compare(j,true,true))return 3;
                if(T==64){j.r.gen=3;}
                else for(int t=0;t<T;t++){j.r.n[t]=t?197:n;j.r.k[t]=t?197:512;}
                if(!compare(j,false,true))return 4;
                if(T==2){j.nullrow=true;if(!compare(j,true,false))return 5;}
            }
        }
    }
    for(int n:{0,1,7,8,9,511,512,513,16383,16384,16385,32768,262144}){
        Job j{64,0,0,{},1,false,false};
        j.r.gen=4;j.r.blk=8;j.r.p0=std::max(0,n-64);j.r.kcap=CS;
        j.n=(j.r.p0+j.T+7)/8;j.stride=j.n+3;
        if(!compare(j,false,false))return 7;
    }
    for(int mode=0;mode<4;mode++){
        for(int i=0;i<MaxScores;i++){
            if(!mode)h->scores[i]=0.f;
            else if(mode==1)h->scores[i]=float(i%7)-3.f;
            else if(mode==2)h->scores[i]=i%2?-INFINITY:INFINITY;
            else{uint32_t u=rng();std::memcpy(&h->scores[i],&u,4);}
        }
        OK(hipMemcpy(d->scores,h->scores,sizeof(h->scores),hipMemcpyHostToDevice));
        // Unequal rows. One row can shrink to exactly k records while its
        // neighbor triggers partitioning. Keep ties in the original order.
        for(int n:{16384,16385,32769,65537,131073,262144})
        for(int other:{0,1,511,512,513,4097,16384})
        for(int active:{0,1}){
            Job j{2,n,n+3,{},8,true,false};
            j.r.n[active]=other;j.r.k[active]=std::min(other,512);
            j.r.n[1-active]=n;j.r.k[1-active]=512;
            j.r.use_cand_mask=1;j.r.cand_mask=1u<<active;
            if(!compare(j,false,false))return 8;
        }
        for(int n:{0,1,513,1037,16385,262144}){
            Job j{2,n,n+3,{},1,false,false};
            j.r.n[0]=j.r.n[1]=n;j.r.k[0]=512;j.r.k[1]=2048;
            if(!compare(j,false,false))return 6;
        }
    }
    if(!split)return 9;
    printf("guarded score=%d pick=%d split=%d\n",scored,picked,split);
    OK(hipEventDestroy(a));OK(hipEventDestroy(b));OK(hipFree(d));delete h;
}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", required=True, type=Path)
    parser.parse_args().emit.write_text(source(), encoding="utf-8")
