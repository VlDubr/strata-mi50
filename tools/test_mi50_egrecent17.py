"""Preserve CLOCK victims, payloads and references across warm-cache selection."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"

CPP = r"""
#include "ds4_egburst17.hpp"
#include <cassert>
#include <numeric>
#include <random>
#include <set>
using namespace strata::ds4;
using E=EgBurst17;
using C=EgRowCache;
constexpr size_t epoch=131072;
static void insert(C& c,uint64_t key) {
    auto* p=c.put(key);assert(p);
    for(size_t j=0;j<c.bytes();++j)p[j]=uint8_t(key+j*17);
}
static std::vector<uint64_t> selected(C& c,size_t n) {
    auto slots=c.warm_slots17(n);
    std::vector<uint64_t> out;
    assert(slots.size()==std::min(n,c.size()));
    assert(std::set<uint32_t>(slots.begin(),slots.end()).size()==slots.size());
    for(uint32_t s:slots){
        uint64_t k;const uint8_t* p;
        assert(c.warm_row17(s,k,p));
        for(size_t j=0;j<c.bytes();++j)assert(p[j]==uint8_t(k+j*17));
        out.push_back(k);
    }
    assert(std::set<uint64_t>(out.begin(),out.end()).size()==out.size());
    return out;
}
static void fixtures(){
    C c;
    c.init(8,144,false);assert(!c.recent_start17());
    c.init(0,144,true);assert(!c.recent_start17());
    c.init(E::base,144,true);assert(c.recent_start17());
    for(size_t s=0;s<4000;++s)insert(c,s);
    for(uint32_t k:{1250,66,3000,70,0,64,5}){
        c.recent_batch17(epoch);assert(c.find(k));assert(c.find(k));
    }
    assert((selected(c,4)==std::vector<uint64_t>{70,0,64,5}));
    assert((selected(c,6)==std::vector<uint64_t>{1250,3000,70,0,64,5}));
    assert(selected(c,0).empty() && selected(c,4000).front()==0);
    C moved=std::move(c);
    assert(selected(moved,1).front()==5);
    moved.init(4097,144,true);
    for(uint32_t k=0;k<4097;++k)insert(moved,k);
    assert(selected(moved,1).front()==4096);
    // Compare each row selection with the reference after every real eviction.
    // Repeated rotations must not leave a single old reference attached to a reused slot.
    std::mt19937_64 rnd(0x171717);
    for(unsigned cap:{1,3,63,64,65,112,4095,4096,4097,8703}){
        C old,opt;old.init(cap,144,true);opt.init(cap,144,true);assert(opt.recent_start17());
        for(uint64_t j=0;j<cap;++j){insert(old,j);insert(opt,j);}
        for(int t=0;t<45;++t){
            for(int i=0;i<6;++i){
                opt.recent_batch17(epoch);
                for(int v=0;v<80;++v){
                    auto k=rnd()%(cap+100);
                    assert(!!old.find(k)==!!opt.find(k));
                }
            }
            selected(opt,1+rnd()%cap);
            for(int j=0;j<7;++j){
                uint64_t k=UINT64_MAX-7*t-j;
                insert(old,k);insert(opt,k);
            }
            assert(selected(old,cap)==selected(opt,cap));
            assert(selected(old,cap/2)==selected(opt,cap/2));
        }
    }
    // Real burst controller helpers with only the test capacity changed.
    C ref,opt;ref.init(E::base,144,true);opt.init(E::base,144,true);assert(opt.recent_start17());
    uint64_t top=0;
    for(int round=0;round<6;++round){
        while(true){
            while(ref.size()<ref.capacity()){insert(ref,top);insert(opt,top++);}
            opt.recent_batch17(epoch);
            auto v=selected(ref,ref.size());
            for(size_t j=0;j<v.size();j+=31){assert(ref.find(v[j]));assert(opt.find(v[j]));}
            opt.recent_batch17(epoch);
            selected(opt,481);
            if(ref.capacity()==E::limit)break;
            assert(E::grow(ref)&&E::grow(opt));
        }
        while(ref.capacity()>E::base){
            assert(E::trim(ref)==E::trim(opt));
            { auto x=selected(ref,701),y=selected(opt,701); if(x!=y){for(size_t z=0;z<x.size();++z)if(x[z]!=y[z]){fprintf(stderr,"round %d cap %zu index %zu ref %zu actual %zu\n",round,ref.capacity(),z,x[z],y[z]); break;}}assert(x==y); }
        }
        for(int i=0;i<211;++i){insert(ref,top);insert(opt,top++);}
        assert(selected(ref,ref.size())==selected(opt,opt.size()));
    }
#ifdef FAIL_ALLOC
    // Exercise both allocation failures in a partially populated last block.
    for(int fail:{1,2,3}){
        C old,recent;old.init(8193,1,true);recent.init(8193,1,true);assert(recent.recent_start17());
        for(size_t k=0;k<8193;++k){insert(old,k);insert(recent,k);}
        for(size_t k:{0,4096,8192}){
            recent.recent_batch17(epoch);
            assert(old.find(k)&&recent.find(k));
        }
        for(size_t k:{11,4123,8192})assert(old.find(k)&&recent.find(k));
        fail_recent17=fail;
        recent.recent_batch17(epoch);
        assert(fail_recent17==0);
        assert(selected(old,64)==selected(recent,64));
        for(size_t k=8193;k<8200;++k){insert(old,k);insert(recent,k);}
        assert(selected(old,8193)==selected(recent,8193));
    }
#endif
    puts("PASS epochs / CLOCK / tails / burst / allocation fault");
}

int main() { fixtures(); }
"""


@unittest.skipUnless(sys.platform == "linux", "Linux anonymous mappings required")
class Recent(unittest.TestCase):
    def test_reference_bits_and_restart_order(self):
        compiler = os.environ.get("CXX", "g++")
        if not shutil.which(compiler):
            self.skipTest("C++17 compiler unavailable")
        burst = (SRC / "ds4_egburst17.hpp").read_text(encoding="utf-8")
        cache = (SRC / "ds4_engram_io.hpp").read_text(encoding="utf-8")
        # Keep the actual tail lengths. Drop only whole blocks.
        for old, new in (("(2ull << 30) / 144", "4096 + 3640"),
                         ("(4ull << 30) / 144", "3*4096 + 3185")):
            self.assertEqual(burst.count(old), 1)
            burst = burst.replace(old, new)
        fault = "next[i].reset(new uint64_t[kBlock / 64]());"
        self.assertEqual(cache.count(fault), 1)
        cache = cache.replace("class EgRowCache {", "inline int fail_recent17 = 0;\nclass EgRowCache {")
        cache = cache.replace(fault, "if (fail_recent17 && !--fail_recent17) throw std::bad_alloc();\n" + fault)
        with tempfile.TemporaryDirectory() as folder:
            temp = Path(folder)
            (temp / "ds4_egburst17.hpp").write_text(burst, encoding="utf-8")
            (temp / "ds4_engram_io.hpp").write_text(cache, encoding="utf-8")
            flags = ["-std=c++17", "-Wall", "-Wextra", "-Werror", "-O1", "-pthread", "-I", str(temp),
                     "-I", str(SRC), "-DSTRATA_USE_HIP", "-DSTRATA_EXPERIMENTAL_GFX906", "-DFAIL_ALLOC"]
            if os.environ.get("UBSAN") == "1":
                flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
            subprocess.run([compiler, *flags, "-x", "c++", "-", "-o", "test"], cwd=temp, timeout=100,
                           input=CPP, text=True, check=True)
            subprocess.run(["./test"], cwd=temp, timeout=40, check=True)


if __name__ == "__main__":
    unittest.main()
