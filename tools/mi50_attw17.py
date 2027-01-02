#!/usr/bin/env python3
"""Emit a standalone HIP check for the MI50 full-window decode path.

Compile as in mi50_att17.py. Run with a GPU index and an integer random seed.
The baseline uses the same dispatch with no spare scratch query. Compare the
result, selected KV, scratch bounds and fallback against sparse_attn_kernel.
"""
import argparse
from pathlib import Path

import mi50_att17 as base


def gpu():
    k=(base.SRC/"ds4_kernels.cu").read_text(encoding="utf-8")
    h=(base.SRC/"ds4_kernels.cuh").read_text(encoding="utf-8")
    nums=(base.SRC/"ds4_numerics.cuh").read_text(encoding="utf-8")
    prefix=(base.HEAD
            +base.part((base.SRC/"ds4_launch.h").read_text(encoding="utf-8"),"template <class... KA","// (the Metal")
            +base.part(h,"struct AttnScratch {","void sparse_attn(")
            +base.part(h,"constexpr int kKvBf16 =","/// h[t][s][e]")
            +base.part(nums,"__device__ __forceinline__ float e4m3_value","/// v rounded")
            +base.part(k,"__device__ __forceinline__ float e2m1_val14","// a UE8M0 scale")
            +base.part(k,"__device__ __forceinline__ float bf16f","__device__ __forceinline__ uint16_t f2bf16")
            +base.part(k,"__device__ __forceinline__ float warp_sum","// block-wide sum")
            +base.part(k,"template<int Offset, bool Fast>","// a warp a token: lane j")
            +base.part(k,"constexpr int kAttTile =","// --------")
            +base.part(k,"constexpr int kStage = 16;","// unpack_sel_kernel over"))
    return ("#include <chrono>\n"+prefix+base.part(h,"struct KvPtrs {","/// index_score over")
            +base.function_body(k,"__global__ void __launch_bounds__(kThreads) unpack_sel_multi_kernel")
            +(base.SRC/"ds4_att13.inc").read_text(encoding="utf-8")
            +(base.SRC/"ds4_attw17.inc").read_text(encoding="utf-8")
            +base.function_body(k,"static void mi50_decode_attn_launch(")
            +GPU)


GPU = r"""
#define OK(expr) do{hipError_t e=(expr);if(e!=hipSuccess){fprintf(stderr,"%s: %s\n",#expr,hipGetErrorString(e));std::exit(1);}}while(0)
constexpr int H=64,D=512,Cap=512,W=129,Pad=32,K=4096;
constexpr float Scale=0.04419417382415922f;
struct Data {
    float q[2*H*D],sink[H];
    uint16_t w[2*W*D],kv[3*Cap*D];
    uint8_t packed[2][K*288];
    int ids[2*Cap];
    float y[Pad+2*H*D+Pad];
};
struct Shape { int T,R,p0,p1; bool timed; }; // p0,p1 are context lengths including current token; p1=0 means same run
struct Case { AttnRows ar{}; int T,ws,most; KvPtrs ptr{}; };
void unpack(Data* d,const Case& c){
    if(c.ws){
        if(c.most)unpack_sel_multi_kernel<<<dim3(cdiv(c.most,kStage),c.T),256>>>(c.ptr,d->ids,Cap,c.ar,Cap,d->kv);
    }else{
        unpack_sel_kernel<<<dim3(Cap/kStage,c.T),256>>>(c.most?d->packed[0]:nullptr,d->ids,Cap,c.ar,Cap,d->kv);
    }
}
template<int Q>
void launch(Data* d,const Case& c) {
    unpack(d,c);
    const dim3 grid(64,c.T);
    if constexpr(Q==0)
        sparse_attn_kernel<true,0><<<grid,256>>>(d->q,d->w,d->kv,nullptr,Cap,c.ar,d->sink,H,D,Scale,d->y+Pad,c.ws);
    else {
        AttnScratch scr{d->kv,Q == 1 ? c.T : 3,Cap};
        mi50_decode_attn_launch(d->q,d->w,c.ws,&scr,c.ar,d->sink,c.T,Scale,d->y+Pad,nullptr);
    }
}
struct Trial {const char* name;void (*f)(Data*,const Case&);std::vector<float> us;};
int main(int argc,char** argv){
    if(argc!=3 || setenv("DS4_MI50_ATW17","1",1))return 1;
    const auto start=std::chrono::steady_clock::now();
    auto elapsed=[&](){return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();};
    const int id=atoi(argv[1]);
    OK(hipSetDevice(id));
    hipDeviceProp_t prop{};
    OK(hipGetDeviceProperties(&prop,id));
    if(strncmp(prop.gcnArchName,"gfx906",6) || (prop.gcnArchName[6] && prop.gcnArchName[6]!=':') || prop.warpSize!=64)return 1;
    printf("%s GPU%d, 5 x 12 launches in us including real selected FP4 unpack; ref=att13\n",prop.gcnArchName,id);
    auto h=new Data{};Data* d;
    OK(hipMalloc(&d,sizeof(Data)));
    std::mt19937 rng((unsigned)atoi(argv[2]));
    auto val=[&](){return std::uniform_real_distribution<float>(-1.f,1.f)(rng);};
    for(float& x:h->q)x=val()*0.02f;
    for(float& x:h->sink)x=val()*3.f;
    for(auto& x:h->w){float v=val()*32.f;uint32_t u;memcpy(&u,&v,4);x=u>>16;}
    for(auto& bank:h->packed)
        for(size_t i=0;i<sizeof(bank);++i)bank[i]=uint8_t(i%288<256?rng()%256:1+rng()%3);
    OK(hipMemcpy(d,h,sizeof(Data),hipMemcpyHostToDevice));
    std::vector<Trial> trials={{"legacy",launch<0>,{}},{"att13",launch<1>,{}},
        {"atw17",launch<2>,{}},
    };
    hipEvent_t a,b; OK(hipEventCreate(&a)); OK(hipEventCreate(&b));
    std::vector<float> ref(sizeof(h->y)/4),got(ref.size());
    std::vector<Shape> shapes;
    for(int R:{0,1,2})for(int T:{1,2}){
        for(int p:{1,2,31,32,33,42,43,63,64,65,85,86,95,96,127,128,129,191,192,193,255,256,257,383,384,385,511,512,513,767,768,769,1023,1024,1025}){
            shapes.push_back({T,R,p,0,false});
        }
        // T=2 timing = independent conversations with identical context length.
        for(int p:{43,64,128,512,640})shapes.push_back({T,R,p,T==2?p:0,true});
        if(R>0){
            // Exact total rows: 64/128 where representable, then 512 and 640.
            for(int p:{32,384*R,512*R,131072,196608,262040}){
                if((p==32 && R==2) || p==512)continue;
                shapes.push_back({T,R,p,T==2?p:0,true});
            }
        }
        if(T==2){
            for(int p:{1,63,64,127,128,129,511,512,1023})shapes.push_back({T,R,p,131072,p==63 || p==128});
            shapes.push_back({2,R,131072,0,true});
        }
    }
    int checked=0,split=0;
    std::vector<uint16_t> unpack_ref;
    for(auto s:shapes){
        if(elapsed()>22.){printf("budget reached after %d shapes\n",checked); return 3;}
        Case c{};
        c.T=s.T;c.ws=s.p1?W:0;
        std::fill_n(h->ids,2*Cap,-1);
        for(int t=0;t<s.T;++t){
            const int len=t && s.p1?s.p1:s.p0+t;
            const int groups=s.R?len/s.R:0;
            c.ar.nwin[t]=std::min(128,len);
            c.ar.win0[t]=129+(c.ws?0:t)-c.ar.nwin[t];
            c.ar.nsel[t]=std::min(Cap,groups);
            c.ptr.ptr[t]=groups?d->packed[t]:nullptr;
            c.most=std::max(c.most,c.ar.nsel[t]);
            for(int i=0;i<c.ar.nsel[t];i++)
                h->ids[t*Cap+i]=groups<=Cap?i:(i*137+t*17)%std::min(groups,K);
        }
        bool full=true;
        for(int t=0;t<c.T;++t)full &= c.ar.nwin[t]==128 && c.ar.nsel[t]==512;
        split+=full;
        OK(hipMemcpy(d->ids,h->ids,sizeof(h->ids),hipMemcpyHostToDevice));
        for(auto& trial:trials){
            trial.us.clear();
            OK(hipMemset(d->y,0xa5,sizeof(h->y)));
            OK(hipMemset(d->kv,0xff,sizeof(h->kv)));
            trial.f(d,c);OK(hipGetLastError());
            OK(hipMemcpy(got.data(),d->y,sizeof(h->y),hipMemcpyDeviceToHost));
            OK(hipMemcpy(h->kv,d->kv,sizeof(h->kv),hipMemcpyDeviceToHost));
            const int used=c.T*Cap*D;
            if(&trial==trials.data()){
                ref=got;
                unpack_ref.assign(h->kv,h->kv+used);
            } else if(memcmp(unpack_ref.data(),h->kv,2*used)){
                printf("modified selection T=%d mode=%s\n",c.T,trial.name);
                return 2;
            }
            const bool active=full && trial.f == launch<2>;
            for(int j=used;j<3*Cap*D;++j){
                const int ix=(j-used)/2;
                const bool guard=!active || ix>=c.T*H*mi50_attw17::Pitch || ix%mi50_attw17::Pitch>=651;
                if(guard && h->kv[j]!=0xffff){
                    printf("scratch overrun T=%d at=%d mode=%s\n",c.T,j,trial.name);
                    return 2;
                }
                if(!guard && (j&1) && (h->kv[j]&0x7f80)==0x7f80){
                    printf("missing or nonfinite scratch T=%d at=%d mode=%s\n",c.T,j,trial.name);
                    return 2;
                }
            }
            for(int i=0;i<(int)ref.size();++i){
                const bool guard=i<Pad || i>=Pad+c.T*H*D;
                uint32_t bits;memcpy(&bits,&got[i],4);
                if((guard?bits!=0xa5a5a5a5u:!std::isfinite(got[i])) || memcmp(&ref[i],&got[i],4)){
                    printf("mismatch T=%d R=%d p0=%d p1=%d mode=%s i=%d ref=%a got=%a\n",c.T,s.R,s.p0,s.p1,trial.name,i,ref[i],got[i]);
                    return 2;
                }
            }
        }
        ++checked;
        if(!s.timed || !full)continue;
        int n=(int)trials.size()-1;
        for(int r=0;r<5;++r)for(int j=0;j<n;++j){
            if(elapsed()>22.){printf("budget reached during timing %d\n",checked);return 3;}
            auto& trial=trials[1+(j+r*7)%n];
            OK(hipEventRecord(a));
            for(int z=0;z<12;++z)trial.f(d,c);
            OK(hipEventRecord(b));OK(hipEventSynchronize(b));OK(hipGetLastError());
            float ms;OK(hipEventElapsedTime(&ms,a,b));trial.us.push_back(ms*1000.f/12);
        }
        for(int i=1;i<=n;++i){
            auto& trial=trials[i];
            std::sort(trial.us.begin(),trial.us.end());
            printf("%d %d %d %d ws=%d %d+%d %d+%d %-13s %.3f %.3f %.3f %+.2f%% exact=%d\n",
                  c.T,s.R,s.p0,s.p1,c.ws,c.ar.nwin[0],c.ar.nsel[0],c.ar.nwin[1],c.ar.nsel[1],trial.name,
                  trial.us[2],trial.us.front(),trial.us.back(),100.f*(trial.us[2]/trials[1].us[2]-1),c.T*H*D);
        }
        fflush(stdout);
    }
    OK(hipEventDestroy(a));OK(hipEventDestroy(b));OK(hipFree(d));delete h;
    if(split!=42)return 4;
    printf("exact %d guarded cases per mode, split=%d %.3fs\n",checked,split,elapsed());
}
"""


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--emit", required=True, type=Path)
    cli.parse_args().emit.write_bytes(gpu().encode("utf-8"))
