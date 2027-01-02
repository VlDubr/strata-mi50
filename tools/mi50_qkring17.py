#!/usr/bin/env python3
"""MI50 T=1/2 Q RoPE + KV norm/RoPE/FP8 + owner-safe ring refresh.
From strata-gfx906:
python3 -B tools/mi50_qkring17.py --emit /tmp/qkring17.cu
hipcc -std=c++17 -O3 -x hip --offload-arch=gfx906 -DSTRATA_USE_HIP=1 \
 -DSTRATA_EXPERIMENTAL_GFX906=1 -Iengine/include/strata/hip_compat -Iengine/include \
 -Iengine/src/dsv41_mi50 -Iengine/third_party/ggml /tmp/qkring17.cu -o /tmp/qkring17
timeout 20s /tmp/qkring17 0
python3 -B tools/mi50_qkring17.py --host-test
"""
import argparse
from pathlib import Path
import tempfile
import subprocess
import os
from mi50_att17 import SRC, part, function_body


def common():
    cu=(SRC/"ds4_kernels.cu").read_text(encoding="utf-8")
    h=(SRC/"ds4_kernels.cuh").read_text(encoding="utf-8")
    n=(SRC/"ds4_numerics.cuh").read_text(encoding="utf-8")
    return "".join((
        "constexpr int kThreads = 256;\n",
        part(h,"constexpr int kKvBf16 =","/// h[t][s][e]"),
        part(h,"struct Finish {","void finish("),part(h,"struct RingMulti {","void ring_to_ext_multi("),
        function_body(n,"__device__ __forceinline__ float e4m3_value"),
        function_body(n,"__device__ __forceinline__ float e4m3_round"),
        part(cu,"__device__ __forceinline__ float bf16f","// a load of memory another device"),
        part(cu,"__device__ __forceinline__ float fp8_rt","// an E2M1 code's value times"),
        function_body(cu,"__device__ __forceinline__ float ue8m0_val"),
        part(cu,"constexpr int kFinMax =","// ---------------------------------------------------------------- hyper-connections"),
        part(cu,"__global__ void ring_to_ext_kernel","__global__ void ring_restore_kernel"),
        part(cu,"template<int Offset, bool Fast>","// a warp a token: lane j"),
        (SRC/"ds4_qkring17.inc").read_text(encoding="utf-8"), SETUP))


SETUP=r"""
namespace probe {
using namespace ring17;
constexpr int Pad=32;
struct Data {
    float q[2*H*D+Pad],kvr[2*D+Pad],norm[D],freq[64];
    uint16_t ext[2*(N+1)*D+Pad];
    uint8_t rings[2][N*RB+Pad],backup[2*RB+2*Pad];
};
struct Shape {int T,p0,p1,rd,pattern;bool multi,bak;};
void fill(Data* d,Shape s) {
    std::memset(d,0xa5,sizeof(*d));
    std::mt19937 rng(1214+s.pattern);
    auto val=[&](){return (int(rng()%65537)-32768)/8192.f;};
    for(int i=0;i<s.T*H*D;++i)d->q[i]=val();
    for(int i=0;i<s.T*D;++i){
        float v=val();
        if(s.pattern==1)v=i%2?-0.f:0.f;
        if(s.pattern==2)v=(i&31)==0?1.e-5f:val()*1.e-8f;
        if(s.pattern==3)v=(i%7==0?1.e3f:val());
        d->kvr[i]=v;
    }
    for(float& w:d->norm)w=val();
    for(int i=0;i<64;i++)d->freq[i]=std::pow(10000.f,-2.f*i/s.rd);
    for(auto& ring:d->rings)for(int r=0;r<N;r++){
        for(int i=0;i<D;++i)ring[r*RB+i]=(rng()&128)|(rng()%127);
        for(int i=D;i<RB;++i)ring[r*RB+i]=119+rng()%17;
    }
}

template<bool Multi,int Mode>
void launch(Data* d,Shape s){
    RingMulti rm{};
    rm.ring[0]=d->rings[0];rm.ring[1]=d->rings[1];rm.pos[0]=s.p0;rm.pos[1]=s.p1;
    auto* backup=s.bak?d->backup+Pad:nullptr;
    constexpr float eps=1.e-6f;
    if constexpr(Mode==0){
        Finish fq{};
        fq.rd=s.rd;fq.vpp=H;fq.pos=s.p0;fq.freqs=d->freq;
        fq.use_pos_row=Multi;fq.pos_row[0]=s.p0;fq.pos_row[1]=s.p1;
        RUN(finish_kernel<false>,s.T*H,1,d->q,D,(long long)D,fq);
        if constexpr(Multi)RUN(ring_to_ext_multi_kernel,N,s.T,rm,d->ext,N,D);
        else RUN(ring_to_ext_kernel,N,1,rm.ring[0],d->ext,(long long)s.p0,N,D);
        Finish fk{};
        fk.w=d->norm;fk.eps=eps;fk.rd=s.rd;fk.pos=s.p0;fk.freqs=d->freq;fk.quant=1;
        fk.dst=d->ext+N*D;fk.dst_stride=Multi?(N+1)*D:D;
        fk.use_pos_row=Multi;fk.pos_row[0]=s.p0;fk.pos_row[1]=s.p1;
        RUN(finish_kernel<false>,s.T,1,d->kvr,D,(long long)D,fk);
        if constexpr(Multi)RUN(ext_to_ring_multi_kernel,s.T,1,d->ext,rm,N,D);
        else RUN(ext_to_ring_kernel,s.T,1,d->ext,rm.ring[0],(long long)s.p0,N,s.T,D,backup);
    }else{
        if(!qkring17(d->q,d->kvr,d->norm,d->freq,d->ext,rm,Multi,backup,s.T,s.rd,eps,nullptr))
            std::abort();
    }
}
template<int Mode>
void call(Data* d,Shape s){
    if(s.multi)launch<true,Mode>(d,s);else launch<false,Mode>(d,s);
}
struct Trial {const char* name;void (*fn)(Data*,Shape);};
Trial cases[]={{"separate4",call<0>},{"owner1-swz",call<1>}};
void compare(Data* a,Data* b,Shape s,const char* name){
    if(!std::memcmp(a,b,sizeof(Data)))return;
    const auto* x=(const uint8_t*)a; const auto* y=(const uint8_t*)b;
    size_t i=0;while(i<sizeof(Data)&&x[i]==y[i])++i;
    const char* field=i<offsetof(Data,kvr)?"q":i<offsetof(Data,ext)?"inputs":
                      i<offsetof(Data,rings)?"ext":i<offsetof(Data,backup)?"rings":"backup";
    std::fprintf(stderr,"mismatch %s T=%d pos=%d,%d rd=%d multi=%d bak=%d pattern=%d %s byte=%zu ref=%02x got=%02x\n",
                 name,s.T,s.p0,s.p1,s.rd,s.multi,s.bak,s.pattern,field,i,x[i],y[i]);
    std::exit(2);
}
}
"""
GPU=r"""
#define OK(expr) do{hipError_t e=(expr);if(e!=hipSuccess){fprintf(stderr,"%s: %s\n",#expr,hipGetErrorString(e));std::exit(1);}}while(0)
int main(int argc,char** argv){
    using namespace probe;
    if(argc!=2)return 1;
    auto start=std::chrono::steady_clock::now();
    auto elapsed=[&](){return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();};
    const int id=std::atoi(argv[1]);OK(hipSetDevice(id));
    hipDeviceProp_t prop{};OK(hipGetDeviceProperties(&prop,id));
    if(strncmp(prop.gcnArchName,"gfx906",6)||(prop.gcnArchName[6]&&prop.gcnArchName[6]!=':')||prop.warpSize!=64)return 1;
    std::printf("%s GPU%d, 9 x 64 calls in us; delta vs separate4\n",prop.gcnArchName,id);
    auto h=new Data;auto ref=new Data;auto got=new Data;Data* d;
    OK(hipMalloc(&d,sizeof(Data)));
    int checked=0;
    for(int rd:{32,64,128})for(int kind=0;kind<5;kind++)
    for(int p:{0,1,63,64,126,127,128,129,254,255,256,1023,131071,262142})for(int pattern=0;pattern<4;pattern++){
        if(elapsed()>17.){printf("budget reached after %d cases\n",checked);return 3;}
        Shape s{kind<2?1:2,p,262143-p,rd,pattern,kind==4,kind==1 || kind==3};
        fill(h,s);
        for(auto& c:cases){
            OK(hipMemcpy(d,h,sizeof(Data),hipMemcpyHostToDevice));
            c.fn(d,s);OK(hipGetLastError());OK(hipMemcpy(got,d,sizeof(Data),hipMemcpyDeviceToHost));
            if(&c==cases)std::memcpy(ref,got,sizeof(Data));
            else compare(ref,got,s,c.name);
        }
        ++checked;
    }
    printf("bit-exact %d cases per mode including full Q, ext, rings, backup, raw inputs, guards\n",checked);
    hipEvent_t a,b;OK(hipEventCreate(&a));OK(hipEventCreate(&b));
    for(int rd:{64,128})for(int p:{63,128,131071})for(int kind=0;kind<3;kind++){
        Shape s{kind?2:1,p,127,rd,0,kind==2,false};
        fill(h,s);
        std::vector<float> times[2];
        for(int r=-1;r<9;++r)for(int j=0;j<2;++j){
            if(elapsed()>17.){printf("budget reached in timing\n");return 3;}
            int i=r<0?j:(j+r)%2;
            OK(hipMemcpy(d,h,sizeof(Data),hipMemcpyHostToDevice));
            OK(hipEventRecord(a));
            for(int z=0;z<64;++z)cases[i].fn(d,s);
            OK(hipEventRecord(b));OK(hipEventSynchronize(b));OK(hipGetLastError());
            float ms;OK(hipEventElapsedTime(&ms,a,b));
            if(r>=0)times[i].push_back(ms*1000.f/64);
            else{
                OK(hipMemcpy(got,d,sizeof(Data),hipMemcpyDeviceToHost));
                if(!i)std::memcpy(ref,got,sizeof(Data));
                else compare(ref,got,s,cases[i].name);
            }
        }
        for(int i=0;i<2;i++){
            auto& v=times[i];std::sort(v.begin(),v.end());
            printf("T=%d multi=%d pos=%d rd=%d %-12s %.3f %.3f %.3f %+.2f%%\n",s.T,s.multi,p,rd,cases[i].name,
                v[4],v.front(),v.back(),100.f*(v[4]/times[0][4]-1));
        }
        fflush(stdout);
    }
    OK(hipEventDestroy(a));OK(hipEventDestroy(b));OK(hipFree(d));delete h;delete ref;delete got;
    printf("elapsed %.3fs\n",elapsed());
}
"""
INCLUDES=r"""
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
"""
def gpu():
    wrapper=part((SRC/"ds4_launch.h").read_text(encoding="utf-8"),"template <class... KA","// (the Metal")
    return (INCLUDES+"""
#include <cuda_runtime.h>
constexpr int kWin=16;
#define RUN(k,n,m,...) strata_ds4_launch(k,dim3((n),(m)),256,0,nullptr,__VA_ARGS__)
"""+wrapper+common()+GPU)


HOST=r"""
#define __host__
using std::max;
static uint32_t __float_as_uint(float f){uint32_t u;std::memcpy(&u,&f,4);return u;}
static float __uint_as_float(uint32_t u){float f;std::memcpy(&f,&u,4);return f;}
#define rsqrtf(x) (1.f/std::sqrt(x))
static unsigned __shfl_down_sync(unsigned,unsigned,int){std::abort();}
#define RUN(k,n,m,...) do { for (blockIdx.y=0;blockIdx.y<(m);++blockIdx.y) \
    strata_ds4_launch(k,(n),256,0,nullptr,__VA_ARGS__); } while(0)
"""
MAIN=r"""
int main(){
    using namespace probe;
    auto h=new Data;auto ref=new Data;auto got=new Data;
    Shape shapes[]={{1,0,0,64,0,false,false},{1,127,0,128,1,false,true},
                    {1,128,0,64,2,false,false},{2,127,0,64,0,false,true},
                    {2,128,0,32,3,false,false},{2,262142,0,128,0,false,true},
                    {2,131071,0,64,0,true,false},{2,129,255,128,0,true,false}};
    for(auto s:shapes){
        fill(h,s);
        for(auto& c:cases){
            launches=0;
            std::memcpy(got,h,sizeof(Data));
            c.fn(got,s);
            if(&c!=cases)assert(launches==1);
            if(&c==cases)std::memcpy(ref,got,sizeof(Data));
            else compare(ref,got,s,c.name);
        }
        printf("ok T=%d pos=%d,%d rd=%d multi=%d backup=%d\n",s.T,s.p0,s.p1,s.rd,s.multi,s.bak);
    }
    delete h;delete ref;delete got;
}
"""
def host():
    from test_mi50_publish import CPU
    sim=CPU.replace("struct Index { int x; }","struct Index { int x, y; }")
    sim=sim.replace("threads == 1 || threads == 512 || threads == 1024","threads==256")
    sim=sim.replace("blocks <= kWin","blocks <= 512")
    return INCLUDES+sim+HOST+common()+MAIN


def host_test():
    with tempfile.TemporaryDirectory() as d:
        exe=Path(d)/"qkring17"
        subprocess.run([os.environ.get("CXX","c++"),"-std=c++17","-O2","-ffp-contract=off","-x","c++","-","-o",str(exe)],
                       input=host(),text=True,check=True,timeout=60)
        subprocess.run([exe],check=True,timeout=120)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emit",type=Path)
    ap.add_argument("--host-test",action="store_true")
    args=ap.parse_args()
    if args.emit:
        args.emit.write_bytes(gpu().encode())
    if args.host_test:
        host_test()
    if not args.emit and not args.host_test:ap.error("choose --emit FILE and/or --host-test")
