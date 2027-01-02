#!/usr/bin/env python3
"""Host replay of the actual DS4SLOT1 writer, reader and restore path."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"


def harness():
    s = (SRC / "ds4_model.cu").read_text(encoding="utf-8")

    def between(a, b):
        start = s.index(a)
        return s[start:s.index(b, start)]

    return TEST.replace("@CHECK@", between("    struct Check {", "    Check ck[3];")).replace(
        "@METHODS@", between("    const Check& check_at(", "    std::string cached_slot_identity_;")).replace(
        "@WRAPPER@", between("bool Model::slot_load_at(", "std::string Model::slot_identity()"))


TEST = r"""
#include "ds4_marks.hpp"
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
using namespace strata::ds4;
using cudaError_t = int;
constexpr int cudaSuccess=0, cudaMemcpyHostToDevice=1, cudaMemcpyDeviceToHost=2;
int cudaGetLastError(){return 0;}
int cudaSetDevice(int){return 0;}
int cudaStreamSynchronize(int){return 0;}
const char* cudaGetErrorString(int){return "error";}
int h2d=0, fail_at=-1;
int cudaMemcpy(void* dst,const void* src,size_t n,int dir){
    if(dir==cudaMemcpyHostToDevice && ++h2d==fail_at) return 1;
    std::memcpy(dst,src,n);return 0;
}
int cudaMemcpyAsync(void* dst,const void* src,size_t n,int d,int){return cudaMemcpy(dst,src,n,d);}
namespace glm5 { constexpr int kKgRing=8; }

struct Impl {
    @CHECK@
    Check ck[3];
    std::vector<Check> mk;
    int64_t pos=12,mtp_fill=0;
    int long_resume16=0;
    uint64_t mark_clock=0;
    bool slot_held=false,pipe_active=false;
    int sq_bound=0;
    bool short_seq(int s) const {return s!=0;}
    std::string gpu_reset_err_;
    struct { bool glm5=false; int hd=2,win=2,ix_hd=2; } g;
    struct { int eg_vocab=0; std::vector<int> eg_map; } pk;
    struct { int max_context=100; } o;
    struct Layer {
        int nm=1,dev=0,ratio=2;
        uint8_t* win;
        float *c_kv, *c_score, *k_state=nullptr, *k_conv=nullptr;
        uint16_t* i_kg=nullptr;
        std::string name="mock";
    };
    struct Dev {int id=0, st=0;};
    struct Src {int layer=0,ratio=2; std::vector<uint8_t*> ckv,ik;};
    uint8_t w[2][8]{},kv[24]{},ik[12]{};
    float a[4]{},b[4]{};
    std::vector<Layer> L{{1,0,2,w[0],a,b},{1,0,2,w[1],nullptr,nullptr}};
    std::vector<Dev> devs{{}};
    std::vector<Src> srcs{{0,2,{kv},{ik}}};
    std::vector<int32_t> toks=std::vector<int32_t>(12,2),ctoks=toks,imgs;
    Layer& member(Layer& l,int){return l;}
    int marks_cap()const{return kMarksMax;}
    size_t win_rb()const{return 4;}
    size_t ckv_rb()const{return 4;}
    size_t ik_rb()const{return 2;}
    size_t glm5_state_floats()const{return 0;}
    size_t glm5_conv_floats()const{return 0;}
    std::string slot_identity()const{return "test";}
    void reset(){pos=0;}
    bool reset_checked(std::string&){reset();return true;}
    @METHODS@

    Check make(int n,int value) {
        Check c;
        c.pos=n;
        c.win.assign(2,std::vector<uint8_t>(8,value));
        c.comp.resize(4);
        c.comp[0].assign(4,0.f);
        c.comp[1].assign(4,float(value));
        return c;
    }
    void setup(){
        ck[0]=make(10,11);
        ck[1]=make(9,12);
        pin();
        mk.push_back(make(9,55));
        mk.push_back(make(5,66));
        mk.back().shared=true;
        kv[4]=17;
        ik[7]=19;
    }
    std::vector<uint8_t> save(int at=-1) {
        std::string err;
        std::vector<uint8_t> buf;
        slot_held=false;
        auto n=slot_save(buf,err,at);
        assert(n && n==buf.size() && err.empty());
        return buf;
    }
    bool load(const std::vector<uint8_t>& buf,int n=12) {
        std::string err;
        return slot_load(buf.data(),buf.size(),n,err);
    }
};
struct Model {
    Impl* p_;
    bool slot_load_at(const uint8_t*,size_t,int64_t,std::string&,bool*,int64_t,bool&);
};
@WRAPPER@
int main(){
    unsetenv("DS4_MI50_MARK17");
    setenv("DS4_FLOW_STATS","1",1);
    Impl x;x.setup();
    auto old=x.save();
    setenv("DS4_MI50_MARK17","01",1);
    assert(old==x.save());
    setenv("DS4_MI50_MARK17","1",1);
    auto small=x.save();
    for(const auto* blob:{&old,&small}){
        for(int p: {5,9,10,12}){
            Impl prev,fast;
            h2d=0;
            assert(prev.load(*blob) && (p==12 || prev.restore(p)));
            int calls=h2d;
            h2d=0;
            std::string err;
            bool failed=true,dev=true;
            assert(fast.slot_load(blob->data(),blob->size(),12,err,&dev,p,&failed));
            assert(!failed && !dev && fast.pos==p && fast.toks==prev.toks && fast.ctoks==prev.ctoks);
            assert(h2d==calls-(p==12?0:4));
            assert(fast.check_positions()==prev.check_positions() && fast.save()==prev.save());
            for (const char* value : {"0","1","01","1 "}) {
                Impl actual;
                Model m{&actual};
                setenv("DS4_MI50_RESTORE17",value,1);
                int expect=calls;
#if defined(__linux__) && defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
                if(!std::strcmp(value,"1") && p!=12) expect-=4;
#endif
                h2d=0;
                assert(m.slot_load_at(blob->data(),blob->size(),12,err,&dev,p,failed));
                assert(!dev && !failed && actual.pos==p && h2d==expect && actual.save()==prev.save());
                assert(!m.slot_load_at(blob->data(),blob->size(),12,err,&dev,0,failed));
                assert(!m.slot_load_at(blob->data(),blob->size(),12,err,&dev,13,failed));
                actual.pipe_active=true;
                assert(!m.slot_load_at(blob->data(),blob->size(),12,err,&dev,9,failed));
                actual.pipe_active=false;actual.sq_bound=1;
                assert(!m.slot_load_at(blob->data(),blob->size(),12,err,&dev,9,failed));
                assert(!failed && !dev);
            }
        }
        Impl bad;
        bool failed=false,dev=false;
        std::string err;
        assert(!bad.slot_load(blob->data(),blob->size(),12,err,&dev,8,&failed));
        assert(failed && !dev && bad.pos==0);
        for(size_t n=0;n<blob->size();++n){
            Impl cut;
            assert(!cut.slot_load(blob->data(),n,12,err,&dev,9,&failed));
            assert(!dev && !failed);
        }
        for(int k=1;k<=6;++k){
            Impl faulty;
            h2d=0;fail_at=k;
            assert(!faulty.slot_load(blob->data(),blob->size(),12,err,&dev,9,&failed));
            assert(failed==(k>2) && dev==(k<=2) && faulty.pos==0);
        }
        fail_at=-1;
    }
#if defined(__linux__) && defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
    assert(small.size()+x.check_bytes()==old.size());
    assert(x.mark17.saves==1 && x.mark17.same_pos==1 && x.mark17.count==1 && x.mark17.bytes==x.check_bytes());
    assert(x.ck[1].pos==9 && x.ck[2].pos==9);
    auto earlier=x.save(5);
    Impl early;
    assert(early.load(earlier,5) && early.ck[1].pos<0 && early.ck[2].pos<0);
    assert(x.mark17.count==1 && x.mark17.same_pos==1);
    x.ck[1].comp[0][0]=-0.f;
    assert(x.save().size()==old.size() && x.mark17.same_pos==2 && x.mark17.count==1);
    x.pin();
    x.ck[1].comp[1].back()+=1;
    assert(x.save().size()==old.size());
    x.pin();
    x.ck[1].win.back().back()++;
    assert(x.save().size()==old.size());
    x.pin();
    x.ck[1].pos=8;
    assert(x.save().size()==old.size() && x.mark17.same_pos==4);
    x.pin();
    x.ck[1].comp.pop_back();
    assert(!x.same_anchor17());
    x.mark17.report();
    for (auto v: {"0","1"}) {
        setenv("DS4_MI50_MARK17",v,1);
        for(int limit=0;limit<=12;++limit){
            Impl prev,now;
            assert(prev.load(old) && now.load(small));
            assert(now.ck[1].pos<0 && now.ck[2].pos==9);
            assert(now.check_positions()==prev.check_positions() && now.mk.size()==2 && now.mk[1].shared);
            assert(now.kv[4]==17 && now.ik[7]==19 && now.save()==small);
            assert(prev.save()==(v[0]=='1'?small:old));
            assert(prev.restorable(limit)==now.restorable(limit));
            bool ok=prev.restore(limit);
            assert(ok==now.restore(limit) && prev.pos==now.pos);
            assert(!std::memcmp(prev.w,now.w,sizeof(now.w)) && !std::memcmp(prev.b,now.b,sizeof(now.b)));
            if(limit==9) assert(now.w[0][0]==12 && now.b[3]==12.f);
        }
    }
    Impl next;
    assert(next.load(small));
    next.pin();
    assert(next.ck[2].pos==9);
    next.ck[1]=next.make(11,42);
    auto continued=next.save();
    Impl again;
    assert(again.load(continued) && again.ck[1].pos==11 && again.ck[2].pos==9);
    assert(again.restore(9) && again.w[0][0]==12);
    auto bad=small;
    bad.back()^=1;
    assert(!again.load(bad) && !again.pos);
    bad.pop_back();
    assert(!again.load(bad));
    unsetenv("DS4_FLOW_STATS");
    Impl quiet;quiet.setup();
    assert(quiet.save()==small && quiet.mark17.saves==0);
#else
    assert(old==small && !x.mark17.saves);
#endif
}
"""


class Mark17(unittest.TestCase):
    def test_roundtrip(self):
        for define in ([], ["-DSTRATA_USE_HIP", "-DSTRATA_EXPERIMENTAL_GFX906"]):
            flags = ["-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(SRC), *define]
            if os.environ.get("UBSAN") == "1":
                flags.extend(["-fsanitize=undefined", "-fno-sanitize-recover=all"])
            with tempfile.TemporaryDirectory() as d:
                exe = str(Path(d) / "test")
                subprocess.run([os.environ.get("CXX", "c++"), *flags, "-x", "c++", "-", "-o", exe],
                               input=harness(), text=True, check=True)
                subprocess.run([exe], cwd=d, check=True)


if __name__ == "__main__":
    unittest.main()
