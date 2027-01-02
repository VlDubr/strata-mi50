#!/usr/bin/env python3
"""Replay the MI50 FFN and gate call site with an ordered host launch recorder."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SRC = Path(__file__).resolve().parents[1] / 'engine/src/dsv41_mi50'


def part(s, a, b):
    p = s.index(a)
    return s[p:s.index(b, p)]


def core(cu):
    return (part(cu, "static bool mi50_wave64()", "static bool mi50_decode_router(") +
            part(cu, "static bool mi50_decode_router(", "\n}") + "\n}\n" +
            part(cu, "bool try_rt17(", "\n#endif\n\nvoid hc_split("))


def kernel(cu):
    return part(cu, "// The previous launch produced all 24 mixes", "static bool mi50_wave64()")


def cpu(cu, model, header):
    return (MAIN.replace("@DECL@", part(header, "bool try_rt17(", ");")+");")
            .replace("@CORE@", core(cu)).replace("@KERNEL@", kernel(cu))
            .replace("@PAIR@", part(model, "const bool hc_pair =", ";")+";")
            .replace("@SITE@", part(model, "        bool gate_ready17 = false;", "            const unsigned sq = wp.seq[l.il];")))


MAIN = r"""
#include <cassert>
#include <initializer_list>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#define __global__
#define __launch_bounds__(...)
using cudaStream_t=int;
struct dim3 {int x,y;dim3(int x_=0,int y_=1):x(x_),y(y_){}};
dim3 blockIdx,threadIdx;
constexpr int cudaSuccess=0;
struct cudaDeviceProp {int warpSize; const char* gcnArchName;};
int device=0;
int cudaGetDevice(int* d){*d=device;return 0;}
int cudaGetDeviceProperties(cudaDeviceProp* p,int d){
    p->warpSize=d==1?32:64;
    p->gcnArchName=d==2?"gfx9060":d==3?"gfx908":d==0?"gfx906:sramecc+":"gfx906";
    return d==4;
}
constexpr int width=5120;
alignas(64) float hidden[2*4*width], weights[24*4*width], gate[384*width], scale[3], base[24], norm[width];
struct Dev {
    alignas(64) float mixes[64], dest[2048], prev[16], pre1[16], pre2[16], post[16], comb[128], in[2*width];
    unsigned counts[2]{};
    unsigned* hccnt=counts;
    float *h=hidden,*mix=mixes,*x=in,*glog=dest,*pre=pre1,*f_pre=pre2,*a_pre=prev,*f_post=post,*f_comb=comb;
    bool hc_decode=true,direct_pre=true;
} d;
struct Layer {
    int il=0,n_exp=384;
    bool mtp=false;
    const float *attn_norm=norm,*ffn_norm=norm,*hcf_fn=weights,*hcf_scale=scale,*hcf_base=base,*gate_w=gate;
} l;
struct {bool glm5=false;int sinkhorn=20;float eps=1.e-6f,hc_eps=1.e-4f;} g;
struct {bool gguf=true;}pk;
struct {bool async=true;}wp;
bool dump_s=false;int nm=1,D=width,H=4;
int dec=0,mix=0,pre_norm=0,gemv=0,glm=0,launches=0,split_calls=0,gate_calls=0;
constexpr cudaStream_t stream=9;
float* next(){return d.direct_pre?d.pre:d.f_pre;}
template<bool Fast> void hc_split_body(const float* mx,int t,int lane,const float* sc,const float* b,int h,int it,float eps,
                                      float* pre,float* post,float* comb){
    assert(Fast && h==4 && t==threadIdx.x/32 && lane==threadIdx.x%32 && blockIdx.x==0);
    assert(mx==d.mix+32*t && sc==scale && b==base && it==20 && eps==g.hc_eps);
    assert(pre==next() && post==d.f_post && comb==d.f_comb);
    ++split_calls;
}
template<int T,int NT,int U> void mi50_gate_rows(int block,const float* w,const float* x,float* y){
    static_assert(T==1?(NT==128 && U==2):(T==2 && NT==64 && U==20));
    assert(w==gate && x==d.x && y==d.glog);
    assert(block==blockIdx.x-1 && block>=0 && block*NT+threadIdx.x==gate_calls);
    ++gate_calls;
}
int8_t q[2*width];
float scales[2*width/32];
int16_t sums[2*width/16];
struct { int8_t* q; float* d; int16_t* sums; } pending_q{};
int packed=0;
void rtq17_pack(int i,float v,int8_t* a,float* b,int16_t* c){
    assert(i==packed++ && v==d.x[i] && a==q && b==scales && c==sums);
}
@KERNEL@
template<bool Last>void hc_decode_kernel(const float*h,const float*fn,float eps,float*mx,unsigned*cnt,
    const float*sc,const float*b,int it,float heps,float*pre,float*post,float*comb,const float*prev,const float*n,float*x){
    assert(!Last && h==d.h && fn==weights && eps==g.eps && mx==d.mix && cnt==d.hccnt);
    assert(sc==scale && b==base && it==20 && heps==g.hc_eps && pre==next() && post==d.f_post && comb==d.f_comb);
    assert(prev==d.a_pre && n==norm && x==d.x);
}
int rows;
template<class F, class... A>void strata_ds4_launch(F f,dim3 grid,int nt,int shared,int s,A... a){
    assert(s==stream && shared==0);
    if(!launches++){
        assert(grid.x==25 && grid.y==rows && nt==1024);
        f(a...);
    }else{
        assert(launches==2 && grid.y==1 && grid.x==(rows==1?97:193)+(pending_q.q?(rows==1?40:160):0) && nt==(rows==1?128:64));
        for(blockIdx.x=0;blockIdx.x<grid.x;++blockIdx.x)
            for(threadIdx.x=0;threadIdx.x<nt;++threadIdx.x)f(a...);
        assert(split_calls==32*rows && gate_calls==384*32);
    }
}
@DECL@
@CORE@
void run(int T,bool expect) {
    int s=stream,p0=0;
    rows=T;packed=0;
    dec=mix=pre_norm=gemv=glm=launches=split_calls=gate_calls=0;
    auto hc_decode=[](auto...){++dec;};
    auto hc_mix_split=[](auto...){++mix;};
    auto hc_pre_norm=[](auto...){++pre_norm;};
    auto gate_f32=[](auto...){++glm;};
    auto gemv_f32=[](auto...){++gemv;};
    auto dump_sub=[](auto&&...){};
    @PAIR@
    @SITE@
    }
    assert(packed==(expect && pending_q.q ? width*T : 0));
    assert(gate_ready17==expect && launches==2*expect);
    assert(dec==(hc_pair && !expect) && mix==!hc_pair && pre_norm==!hc_pair);
    assert(glm==(wp.async && g.glm5) && gemv==(wp.async && !g.glm5 && !expect));
    assert(!d.counts[0] && !d.counts[1]);
}
int main(int argc,char** argv){
    assert(argc==2);
    bool active=std::atoi(argv[1]);
    for(bool direct:{false,true}){
        d.direct_pre=direct;
        for(int t:{1,2}){
            run(t,active);
            pending_q={q,scales,nullptr}; run(t,false);
            pending_q={q,scales,sums}; run(t,active);
            pending_q={};
#define REJECT(field,bad) do{auto saved=field;field=bad;run(t,false);field=saved;}while(false)
            REJECT(wp.async,false); REJECT(pk.gguf,false);REJECT(g.glm5,true);REJECT(nm,2);
            REJECT(dump_s,true);REJECT(l.mtp,true);REJECT(l.n_exp,383); REJECT(d.hc_decode,false);
            REJECT(D,4096);REJECT(H,8);REJECT(l.attn_norm,nullptr);REJECT(l.ffn_norm,nullptr);
            REJECT(d.h,d.h+1);REJECT(l.hcf_fn,l.hcf_fn+1);REJECT(l.gate_w,l.gate_w+1);
            REJECT(d.x,d.x+1);REJECT(d.glog,d.x+16);REJECT(d.glog,d.mix+4);REJECT(d.glog,nullptr);
            REJECT(d.a_pre,next());REJECT(d.f_post,next()+1);REJECT(l.gate_w,nullptr);
            REJECT(l.gate_w,d.f_comb);REJECT(l.hcf_scale,d.glog+4);REJECT(l.hcf_base,nullptr);
            REJECT(d.hccnt,nullptr); REJECT(d.mix,d.glog); REJECT(d.x,d.f_post);
            for(int id:{-1,1,2,3,4})REJECT(device,id);
            device=5;run(t,active);device=0;
            run(t,active);
        }
        run(3,false);run(16,false);
    }
}
"""


class Router17Test(unittest.TestCase):
    def test_ffn_dispatch_and_overlaps(self):
        def load(name):
            return (SRC / name).read_text(encoding="utf-8")

        src = cpu(load("ds4_kernels.cu"), load("ds4_model.cu"), load("ds4_kernels.cuh"))
        extra = ["-fsanitize=undefined", "-fno-sanitize-recover=all"] if os.getenv("UBSAN") else []
        with tempfile.TemporaryDirectory(prefix="router17-") as tmp:
            exe = Path(tmp) / "test"
            subprocess.run(
                [os.environ.get("CXX", "g++"), "-O1", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                 "-DSTRATA_USE_HIP", "-DSTRATA_EXPERIMENTAL_GFX906", *extra, "-x", "c++", "-", "-o", str(exe)],
                input=src, text=True, check=True,
            )
            for a, b in [(None, "1"), ("1", None), ("1", "0"), ("11", "1"), ("2", "1"),
                         ("1", "1"), ("0", "1"), ("1", "11")]:
                with self.subTest(rt17=a, route=b):
                    env = os.environ.copy()
                    for name, val in [("DS4_MI50_RT17", a), ("DS4_MI50_ROUTE_DECODE", b)]:
                        if val is None:
                            env.pop(name, None)
                        else:
                            env[name] = val
                    subprocess.run([exe, str(int(a == b == "1"))], env=env, check=True)


if __name__ == "__main__":
    unittest.main()
