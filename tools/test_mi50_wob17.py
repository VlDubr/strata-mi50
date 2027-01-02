"""Replay HC publication, eligibility and layer fallback using the production sources."""
from pathlib import Path
import os
import subprocess
import tempfile
import unittest

from mi50_att17 import SRC, function_body, part


def source():
    def read(name):
        return (SRC / name).read_text(encoding="utf-8")
    gemv = read("ds4_gemv12.inc")
    inc = read("ds4_gemv13.inc")
    gg = read("ds4_gguf.cu")
    iq = read("ds4_iq.cu")
    model = read("ds4_model.cu")
    s = PRE + part(read("ds4_iq.cuh"), "struct MvJob {", "bool mv(const MvJob*")
    s += "struct Jobs { MvJob j[8]; }; namespace mi50_gemv {\n"
    s += part(gemv, "inline bool eligible(", "// Winners from")
    s += "}\nnamespace mi50_gemv13 {\n"
    s += part(inc, "struct Hc4 {", "template<int NC, int K")
    s += function_body(inc, "inline bool enabled()") + "\n}\n"
    s += function_body(iq, "bool wob17_eligible(") + STUB
    s += function_body(gg, "static void iq_job(") + function_body(gg, "bool try_wob17(")
    hc = function_body(read("ds4_kernels.cu"), "__global__ void hc_post_kernel")
    # Model the HIP contraction of the dynamic reference loop on the host.
    term = "comb[(size_t) t * 64 + j * hc + k] * r[(size_t) j * dim + e]"
    assert "a += " + term in hc
    test = MAIN.replace("@HC@", hc.replace("a += " + term, "a = fmaf(" + term.replace(" * r[", ", r[") + ", a)"))
    call = part(model, "            const auto wob = job(", "        } else CK(cudaMemsetAsync(d.ao,")
    tail = part(model[model.index(call):], '        dump_sub(d, "ao",', "        if (dump_l")
    return s + test.replace("@CALL@", call+tail)


class Wob17(unittest.TestCase):
    def test_exact_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "wob"
            flags = ["-fsanitize=undefined", "-fno-sanitize-recover=all"] if os.getenv("UBSAN") else []
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-ffp-contract=off",
                            *flags, "-x", "c++", "-", "-o", str(exe)], input=source(), text=True, check=True)
            for wob,gemv,prev,single in [("1","3","1",False), ("1","1","1",False), ("1","2","1",False),
                                        ("","3","1",False), ("11","3","1",False), ("1","3","0",False),
                                        ("1","3","1",True)]:
                env = dict(os.environ, DS4_MI50_WOB17=wob, DS4_MI50_GEMV=gemv, DS4_MI50_GEMV13=prev)
                env.pop("DS4_QUANT_SINGLE", None)
                if single:
                    env["DS4_QUANT_SINGLE"] = "1"
                mask = gemv if wob=="1" and prev=="1" and not single else "0"
                subprocess.run([exe,mask],env=env,check=True,timeout=10)


PRE = r"""
#include <cassert>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <random>
#include <initializer_list>
#define STRATA_USE_HIP 1
#define STRATA_EXPERIMENTAL_GFX906 1
#define __global__
#define __device__
#define __forceinline__ inline
using cudaStream_t=int;
int device=0;
struct cudaDeviceProp {const char* gcnArchName; int warpSize;};
constexpr int cudaSuccess=0;
int cudaGetDevice(int* d){*d=device;return device<0;}
int cudaGetDeviceProperties(cudaDeviceProp* p,int d){
    *p={d==1?"gfx9060":"gfx906:sramecc+",d==2?32:64};
    return d==3;
}
float leader;
int lane;
float shuffle(float v){if(!lane)leader=v;return leader;}
#define __shfl_sync(mask,v,k,w) shuffle(v)
namespace iq {
constexpr int kMaxJobs=8,kQ5_K=13,kPackedWq17=-17;
template<int> size_t row_bytes_t(int k){return k/256*176;}
"""
STUB = r"""
int launches,flushes;
void wob17_launch(const MvJob& b,const float*,const float*,const float*,float*,int s){
    assert(s==7 && ++launches==flushes && b.n==5120 && b.k==8192);
}
}
namespace x3 {
struct Mat{int fmt=4,K=13,k=8192,n=5120;const void* raw;size_t ld=5632;};
struct MvJob{const Mat* m;const float* xf;float* y;int ncol;size_t xf_cs,y_cs;const float* bias=nullptr;float alpha=1;};
}
alignas(16) int8_t q8[32];
int16_t sums[4];
float scale;
struct Scratch{int8_t* mq=q8;float* md=&scale;int16_t* ms=sums;} storage;
Scratch* scratch(int s){assert(s==7);return &storage;}
struct QuantItems{int n=0;};
void quant_add(QuantItems& it,const float* x,size_t ld,int t,int k,int8_t* q,float* d,int16_t* a){
    assert(!it.n++ && x && ld==8192 && t>=1 && t<=2 && k==8192 && q==q8 && d==&scale && a==sums);
}
void quant_flush(QuantItems& it,int s){assert(it.n==1 && s==7);++iq::flushes;}
constexpr int kFmtGG=4,kFmtWq17=5;
size_t row_stride(const x3::Mat& m){return m.ld;}
namespace gg {
"""
MAIN = r"""
}
struct Dim{int x,y;} threadIdx,blockIdx,blockDim;
@HC@
constexpr int N=5120;
float x[2*8192],ao[2*N],y[2*N],h[8*N],ref[8*N],out[8*N],post[16],comb[128];
struct Dev{float *oa=x,*ao=::ao,*h=::h,*h2=out,*a_post=post,*a_comb=comb;int ar_seq=0,xcnt=0;} d;
struct Layer{bool mtp=false;int il=0;x3::Mat wo_b;} l;
struct {bool gguf=true;} pk;
struct {bool glm5=false;int o_lora=1024;} g;
int nm=1,D=N,H=4,OG=8,NHL=64,HD=512,T,s=7,ag,mi,p0,err,old,hcs,reduces;
bool dump_s,fail;
x3::MvJob job(const x3::Mat& m,const float* a,float* b,int t,size_t ld,size_t ly){return {&m,a,b,t,ld,ly};}
void dump_sub(Dev&,const char*,int,int,int,float*,size_t){}
void allreduce(float*,int,int,int,int,int,int){++reduces;}
void hc_post(float*,float*,float*,float*,int,int,int,float*,int){++hcs;}
bool mv(Dev&,std::initializer_list<x3::MvJob>,int&){++old;return !fail;}
bool layer(){
    bool wob_post=false;
@CALL@
    return true;
}
void check(bool active){
    d=Dev{};old=hcs=reduces=iq::launches=iq::flushes=0;
    assert(layer()==!fail && old==!active && iq::launches==active && iq::flushes==active);
    assert(reduces==(nm>1) && hcs==(!active&&!fail) && d.h==(fail?h:out));
}
int main(int argc,char** argv){
    l.wo_b.raw=q8;
    for(T=1;T<=2;T++){
        bool yes=atoi(argv[1])&T;
        check(yes);
        for(int bad:{-1,1,2,3}){device=bad;check(false);}device=0;
#define BAD(name,val) {auto save=name;name=val;check(false);name=save;}
        BAD(T,3) BAD(nm,2) BAD(pk.gguf,false) BAD(g.glm5,true) BAD(l.mtp,true) BAD(dump_s,true)
        BAD(D,4096) BAD(H,3) BAD(NHL,32) BAD(HD,128) BAD(OG,4) BAD(g.o_lora,512)
        BAD(l.wo_b.raw,q8+1) BAD(l.wo_b.ld,4096) BAD(l.wo_b.k,4096) BAD(l.wo_b.n,128)
        BAD(l.wo_b.K,7) BAD(l.wo_b.fmt,0) BAD(storage.ms,nullptr) BAD(storage.mq,q8+1)
        fail=true;BAD(H,3) fail=false;check(yes);
        auto b=job(l.wo_b,x,ao,T,8192,N);
        auto reject=[&](){assert(!gg::try_wob17(b,7,h,post,comb,out));};
        b.bias=h;reject();b.bias=nullptr;b.alpha=2;reject();b.alpha=1;
        b.xf_cs--;reject();b.xf_cs++;b.y_cs--;reject();b.y_cs++;b.y=out;reject();
        assert(iq::flushes==yes);
    }
    std::mt19937 rng(1214);
    auto f=[&](){return float(int(rng()%65537)-32768)/8192.f;};
    for(float& a:comb)a=f();
    for(float& a:post)a=f();
    for(float& a:h)a=f();
    for(float& a:y)a=f();
    y[0]=-0.f;y[N]=0.f;
    iq::MvJob b;b.y=ao;b.ycs=N;
    for(int t=0;t<2;t++)for(int e=0;e<N;e++){
        blockIdx.y=t;
        float v=y[t*N+e];
        y[t*N+e]=b.alpha*v+0.f;
        for(lane=0;lane<32;lane++)
            iq::mi50_gemv13::store_hc4(b,{h,post,comb,out},lane?NAN:v,e,lane,t);
        for(int k=0;k<4;k++){
            threadIdx.x=k*N+e;
            hc_post_kernel(y,h,post,comb,N,4,ref);
        }
    }
    assert(!memcmp(y,ao,sizeof y) && !memcmp(ref,out,sizeof out));
}
"""
