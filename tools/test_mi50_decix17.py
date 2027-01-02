#!/usr/bin/env python3
"""CPU checks for gfx906 decode top-k dispatch and the singleton threshold."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"


def part(src, begin, end):
    return src[src.index(begin):src.index(end, src.index(begin))]


HEAD = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define STRATA_USE_HIP 1
#define STRATA_EXPERIMENTAL_GFX906 1
#define __device__
#define __forceinline__ inline
using cudaStream_t = int;
struct Rows {
    int n[2]={}, k[2]={}, gen=0, use_cand_mask=0;
    unsigned cand_mask=0;
};
struct dim3 { int x,y; dim3(int a,int b):x(a),y(b){} };
int cdiv(int x,int y){return (x+y-1)/y;}
bool arch=true,index15=true;
bool mi50_wave64(){return arch;}
bool mi50_index15_enabled(){return index15;}
int used, pitch, launches, strips, wide;
void topk(...){used=-1;}
struct Launch {int span,merge,strip,wide,front;};
namespace mi50_index14 {
template<int S,bool M,int N,bool W,bool F>
constexpr Launch partition{S,M,N,W,F};
}
void strata_ds4_launch(Launch k,dim3 grid,int threads,int shared,int stream,
                       const float*,long long,Rows r,const int*,int,int,int*,int,float*,int stride){
    assert(stream==7 && threads==1024 && shared==0 && k.merge==launches++);
    assert(grid.x==(k.merge?1:cdiv(grid.y==1?r.n[0]:std::max(r.n[0],r.n[1]),k.span)));
    if(!k.merge){pitch=stride;used=k.front?k.span:0;wide=k.wide;}
    assert(pitch==stride && used==(k.front?k.span:0) && wide==k.wide);
    strips=k.strip;
}
"""

MAIN = r"""
using Key=uint32_t;
using Entry=std::pair<Key,int>;
using List=std::vector<Entry>;
List pick(const List& x,int k,bool merge){
    if(int(x.size())<=k&&!merge)return x;
    k=std::min(int(x.size()),k);
    if(!k)return {};
    Key mask=0,prefix=0;
    int rank=k;
    for(int pos:{22,11,0}){
        int shift=mi50_index14::decix17_shift(pos);
        Key digits=mi50_index14::decix17_mask(pos);
        int hist[2048]{};
        for(auto e:x)if((e.first&mask)==prefix)++hist[(e.first>>shift)&digits];
        int b=2047;
        while(b>0 && rank>hist[b])rank-=hist[b--];
        assert(rank>0 && rank<=hist[b]);
        mask|=digits<<shift;
        prefix|=Key(b)<<shift;
        if(hist[b]==1)break;
    }
    List gt,eq;
    for(auto e:x){
        if((e.first&mask)>prefix)gt.push_back(e);
        if((e.first&mask)==prefix && int(eq.size())<rank)eq.push_back(e);
    }
    gt.insert(gt.end(),eq.begin(),eq.end());
    if(!merge)std::sort(gt.begin(),gt.end(),[](auto a,auto b){return a.second<b.second;});
    return gt;
}
static float tmp[32768];
int main(int argc,char** argv){
    assert(argc==2);
    bool enabled=std::atoi(argv[1]);
    static float vals[524288];
    static int out[1024],cd[4096];
    Rows r;
    auto run=[&](int n,int T=2,int words=32768,float* buf=tmp,const int* cand=nullptr){
        r.n[0]=n;r.n[1]=std::min(n,197);
        launches=0;used=-2;
        decode_topk(vals,262144,T,r,cand,2048,8,out,512,buf,words,7);
        return used;
    };
    r.k[0]=512;r.k[1]=197;
    for(int T:{1,2})for(int n:{16384,16385,32768,32769,65536,131072,131073,262144}){
        int span=n<=32768?4096:n<=131072?8192:16384;
        bool fast=enabled && span<=8192;
        int need=T*1024*cdiv(n,span);
        assert(run(n,T,need)==(fast?span:0) && wide && launches==2);
        assert(pitch==need/(2*T) && strips==(fast?span/1024:span==16384?8:4));
        assert(run(n,T,need-1)==-1 && !launches);
        assert(run(n,T,need,vals)==-1);
    }
    assert(run(16384,2,32768,tmp,cd)==(enabled?4096:0));
    assert(run(16385,2,32768,tmp,cd)==-1);
    assert(run(16383)==-1 && run(262145)==-1 && run(16384,3)==-1);
    arch=false;assert(run(65536)==-1);arch=true;
    index15=false;assert(run(65536)==0 && !wide);index15=true;
    r.gen=1;assert(run(16384)==-1);r.gen=0;
    r.k[0]=513;assert(run(16384)==-1);
    if(!enabled)return 0;
    std::mt19937 rng(1701);
    for(int n:{16384,16385,16895,16896,16897,32768,32769,65536,131072}){
        int span=n<=32768?4096:8192;
        for(int mode=0;mode<5;mode++)for(int k:{1,511,512}){
            List x,chosen,ref;
            std::vector<Key> keys;
            for(int i=0;i<n;++i){
                Key u=mode==0?rng():mode==1?7:mode==2?i%17:mode==3?
                    (0xff800000u|(rng()%1024)):(i%4==0?0xffffffffu:i%4==1?0:0x7fffffffu+(i&1));
                keys.push_back(u);x.emplace_back(u,i);
            }
            std::nth_element(keys.begin(),keys.end()-k,keys.end());
            auto pivot=keys[n-k];
            for(auto e:x)if(e.first>pivot)ref.push_back(e);
            for(auto e:x)if(e.first==pivot && int(ref.size())<k)ref.push_back(e);
            for(int i=0;i<n;i+=span){
                auto p=pick(List(x.begin()+i,x.begin()+std::min(n,i+span)),k,false);
                chosen.insert(chosen.end(),p.begin(),p.end());
            }
            assert(int(chosen.size())<=span && pick(chosen,k,true)==ref);
        }
    }
}
"""


class Decix17(unittest.TestCase):
    def test_gate_and_lists(self):
        idx = (SRC / "ds4_index14.inc").read_text(encoding="utf-8")
        cu = (SRC / "ds4_kernels.cu").read_text(encoding="utf-8")
        cpp = (HEAD + "namespace mi50_index14 {\n"
               + part(idx, "__device__ __forceinline__ int decix17_shift", "// Each logical warp")
               + "}\n#if 1\n" + part(cu, "static int mi50_long_span(", "\nvoid cand_blocks(") + MAIN)
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "decix"
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-fsanitize=undefined",
                            "-fno-sanitize-recover=all", "-x", "c++", "-", "-o", exe],
                           input=cpp, text=True, check=True)
            for flag in (None, "0", "1", "2", "01", "1 ", ""):
                env = dict(os.environ, DS4_MI50_LONG_TOPK="1")
                env.pop("DS4_MI50_DECIX17", None)
                if flag is not None:
                    env["DS4_MI50_DECIX17"] = flag
                subprocess.run([exe, str(int(flag == "1"))], env=env, check=True)


if __name__ == "__main__":
    unittest.main()
