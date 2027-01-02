#!/usr/bin/env python3
"""Replay the MI50 identity selection and unpack without a GPU."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from mi50_att17 import SRC, part, function_body

HEAD = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define STRATA_USE_HIP 1
#define __global__
#define __launch_bounds__(...)
#define __host__
#define __device__
#define __forceinline__ inline
constexpr int kWin=16;
struct { int x,y; } threadIdx,blockIdx;
struct uint4 { unsigned x,y,z,w; };
#define make_uint4(...) uint4{__VA_ARGS__}
float __uint_as_float(unsigned x){float f;std::memcpy(&f,&x,4);return f;}
unsigned __float_as_uint(float f){unsigned v;std::memcpy(&v,&f,4);return v;}
float __ushort_as_half(unsigned short h) {
    return (h&32768?-1.f:1.f)*((h&0x7fff)<1024?(h&1023)/16777216.f:
        std::ldexp(float(1024+(h&1023)),int((h>>10)&31)-25));
}
#define __half2float(x) (x)
bool split=false,index14=true,wave=true;
bool split_enabled(){return split;}
bool mi50_index14_enabled(){return index14;}
bool mi50_wave64(){return wave;}
"""

CHECK = r"""
int main(int argc,char** argv){
    assert(argc==2);
    Rows r{};
    AttnRows a{};
    AttnScratch scr{};
    uint16_t dummy;
    scr.rows=&dummy; scr.max_t=2; scr.cap=512;
    r.R=1;
    auto ok=[&](int t=2,int ws=129,int heads=64,int hd=512,int stride=512,int cs=2048,int blk=8,int blocks=2048){
        return mi50_short_identity17(r,a,ws,heads,hd,t,stride,cs,blk,blocks,scr);
    };
    for(int t=0;t<2;t++){
        r.n[t]=r.k[t]=a.nsel[t]=128;
        a.nwin[t]=128; a.win0[t]=1;
    }
    const bool enabled=std::strcmp(argv[1],"1")==0;
    assert(ok()==enabled);
    if(!enabled)return 0;
    assert(ok(1,0) && !ok(0) && !ok(3) && !ok(2,128) && !ok(2,0));
    assert(!ok(2,129,32) && !ok(2,129,64,256) && !ok(2,129,64,512,511));
    assert(!ok(2,129,64,512,512,1024) && !ok(2,129,64,512,512,2048,16));
    assert(!ok(2,129,64,512,512,2048,8,2047));
    split=true; assert(!ok()); split=false;
    index14=false; assert(!ok()); index14=true;
    wave=false; assert(!ok()); wave=true;
    scr.max_t=1; assert(!ok()); scr.max_t=2;
    scr.rows=nullptr; assert(!ok()); scr.rows=&dummy;
    scr.cap=511; assert(!ok()); scr.cap=512;
    r.R=0; assert(!ok()); r.R=2;
    r.gen=1; assert(!ok()); r.gen=0;
    r.use_cand_mask=1; assert(!ok()); r.use_cand_mask=0;
    a.gen=1; assert(!ok()); a.gen=0;
    a.nsel[1]=127; assert(!ok()); a.nsel[1]=128;
    r.k[1]=127; assert(!ok()); r.k[1]=128;
    for(int n:{0,-1,513}) {
        for(int t=0;t<2;t++)r.n[t]=r.k[t]=a.nsel[t]=n;
        assert(!ok());
    }
    std::mt19937 rng(1214);
    std::vector<uint8_t> data(2*512*288);
    for(auto& x:data)x=rng();
    for(int n:{0,1,7,8,9,15,16,17,63,64,127,128,255,256,511,512})
    for(int ws:{0,129})for(bool cand:{false,true}){
        KvPtrs kv{};
        std::vector<int> ids(2*512+16,-1),blocks(2*2048+16,-1),want=ids,expected=blocks;
        std::vector<uint16_t> out(2*512*512+32,0xa5a5),ref=out;
        for(int t=0;t<2;t++){
            r.n[t]=r.k[t]=a.nsel[t]=t?512-n:n;
            a.win0[t]=1+(ws?0:t);
            kv.ptr[t]=a.nsel[t]?data.data()+(ws?t:0)*512*288:nullptr;
            for(int i=0;i<a.nsel[t];i++){
                want[8+t*512+i]=i;
                if(cand)expected[8+t*2048+i/8]=i/8;
                for(int p=0;p<16;p++)
                    unpack32(kv.ptr[t]+i*288,p,(uint4*)(ref.data()+16+(t*512+i)*512+p*32));
            }
        }
        assert(ok(2,ws));
        for(int t=0;t<2;t++)for(int i=0;i<std::max(n,512-n);i++)for(int j=0;j<64;j++){
            threadIdx.x=j; blockIdx={i,t};
            short_unpack17(kv,a,ids.data()+8,cand?blocks.data()+8:nullptr,out.data()+16);
        }
        assert(ref==out && expected==blocks && ids==want);
    }
}
"""


def source():
    k, h, num = [(SRC/f).read_text(encoding="utf-8") for f in
                 ("ds4_kernels.cu", "ds4_kernels.cuh", "ds4_numerics.cuh")]
    return (HEAD + part(h, "struct Rows {", "/// The indexer's scores")
            + part(h, "struct KvPtrs {", "/// index_score over")
            + part(h, "struct AttnScratch {", "void sparse_attn(")
            + part(h, "constexpr int kKvBf16 =", "/// h[t][s][e]")
            + function_body(num, "__device__ __forceinline__ float e4m3_value")
            + function_body(k, "__device__ __forceinline__ float e2m1_val14")
            + function_body(k, "__device__ __forceinline__ void unpack32")
            + function_body(k, "static bool mi50_decode_attention(")
            + part(k, "bool mi50_short_identity17(", "void mi50_short_att17(") + CHECK)


class ShortAttention(unittest.TestCase):
    def test_exact(self):
        with tempfile.TemporaryDirectory() as td:
            exe=Path(td)/"test"
            flags=["-fsanitize=undefined","-fno-sanitize-recover=all"] if os.getenv("UBSAN") else []
            subprocess.run([os.environ.get("CXX","c++"),"-std=c++17","-O2","-fno-strict-aliasing",*flags,
                            "-x","c++","-","-o",str(exe)],input=source(),text=True,check=True)
            env=dict(os.environ,DS4_MI50_ATTN_DECODE="1")
            env.pop("DS4_ATTN_PRE",None)
            for mode in ("", "1", "10", "0"):
                subprocess.run([exe,mode],env=dict(env,DS4_MI50_SHORT_ATT17=mode),check=True,timeout=10)


if __name__=="__main__":
    unittest.main()
