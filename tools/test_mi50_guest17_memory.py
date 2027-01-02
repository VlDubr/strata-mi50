"""CPU exercises of the real MI50 short conversation allocator and binding code.

Run with CXX=g++ or CXX=clang++. No device or ROCm headers required.
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"
MODEL = (ROOT / "ds4_model.cu").read_text(encoding="utf-8")


def part(start, end):
    return MODEL[MODEL.index(start):MODEL.index(end, MODEL.index(start))]


STUBS = r"""
#include "ds4_model.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <map>
#include <numeric>

using cudaError_t = int;
constexpr int cudaSuccess = 0;
std::map<void*, int> live;
int selected, oom = -1, bad_sync = -1, bad_arch = -1;
size_t available = 195u << 20;
struct cudaDeviceProp { const char* gcnArchName = nullptr; };
int cudaSetDevice(int id) { selected=id; return 0; }
int cudaGetDeviceProperties(cudaDeviceProp* p, int id) {
    p->gcnArchName = id == bad_arch ? "gfx9060" : "gfx906:sramecc+:xnack-"; return 0;
}
int cudaMemGetInfo(size_t* a, size_t* b) { *a=available; *b=16ull<<30; return 0; }
int cudaGetLastError() { return 0; }
const char* cudaGetErrorString(int) { return "injected"; }
int cudaMalloc(void** p, size_t n) {
    if (selected==oom) return 1;
    *p=std::aligned_alloc(256,n);
    assert(*p && !live.count(*p));
    live[*p]=selected; return 0;
}
int cudaFree(void* p) { assert(live.at(p)==selected); live.erase(p); std::free(p); return 0; }
int cudaMemsetAsync(void* p, int v, size_t n, int st) {
    assert(st==selected); std::memset(p,v,n); return 0;
}
int cudaStreamSynchronize(int st) { assert(st==selected); return selected==bad_sync; }
size_t align256(size_t n) { return (n+255)&~size_t(255); }
struct Dev { int id=0,st=0; std::vector<void*> allocs; size_t caches=17,scratch=9; };
struct Src { int ratio=1; std::vector<uint8_t*> ckv,ik; };
struct Layer {
    int nm=1,dev=0,ratio=0;
    uint8_t* win=nullptr;
    float *c_kv=nullptr,*c_score=nullptr,*k_state=nullptr,*k_conv=nullptr;
    uint16_t *c_lat=nullptr,*i_kg=nullptr,*i_pool=nullptr;
};
struct Impl {
    struct { int seqs=8; int64_t max_context=262144; } o;
    struct { int nl=40,dim=5120,ff=2304,n_exp=384,hd=512,ix_hd=128,win=128; } g;
    struct { bool gguf=true; } pk;
    std::array<int,4> groups{};
    std::vector<Dev> devs{4};
    std::vector<Layer> L{40};
    std::vector<Src> srcs{4};
    bool disk_skip_auto=false,pipe_active=false,pipe_ok=true;
    bool can_pipe_multi() const { return pipe_ok; }
    static Layer& member(Layer& l,int m) { assert(!m);return l; }
    size_t win_rb() const { return 528; }
    size_t ckv_rb() const { return 288; }
    size_t ik_rb() const { return 80; }
    struct LongResume16 { int64_t next=0,end=0; } long_resume16;
    struct FlowCursor {};
    int64_t pos=0,mtp_fill=0;
    float* mtp_ring=nullptr;
    std::vector<int32_t> toks,ctoks;
    std::vector<int> imgs;
    int feed_windows(const int*,int n,int,std::string&) {pos+=n;return 1;}
    bool guarded_feed(const int* tokens,int n,int logits_rows,int after,std::string& err) {
        Impl& p=*this;
        @FEED@
        return false;
    }
    @BODY@
    uint8_t ring=0;
    float partial=0;
    Impl() {
        sq_base.resize(40);
        std::iota(sq_base.begin(),sq_base.end(),0);
        for (int i=0;i<4;i++) {
            devs[i].st=devs[i].id=i;
            srcs[i].ratio=std::array<int,4>{1,4,7,128}[i];
            srcs[i].ckv.assign(4,&ring);
            srcs[i].ik.assign(4,&ring);
            srcs[i].ckv[i]=nullptr;
            srcs[i].ik[(i+1)%4]=nullptr;
        }
        sqs.resize(8);
        for (auto& q:sqs) {
            init_seq_buffers(q,40);
            for (int i=0;i<40;i++) {
                L[i].dev=i/10;
                L[i].ratio=i%2 ? 128 : 0;
                q.win[i]=&ring;
                if (L[i].ratio) q.c_kv[i]=q.c_score[i]=&partial;
            }
            for (int j=0;j<4;j++) {q.ckv[j]=srcs[j].ckv;q.ik[j]=srcs[j].ik;}
        }
        seq_point(0);
    }
    ~Impl() { for (auto& d:devs) for (void* p:d.allocs) {cudaSetDevice(d.id);cudaFree(p);} }
};
"""

TESTS = r"""
int main() {
    std::string err;
    Impl p;
    assert(p.seq_count()==8 && p.short_seq_count()==0 && !p.reset_short_seq(8,err));
#ifdef STRATA_USE_HIP
    for (const char* mode:{"","0","01","1x","2"}) {
        setenv("DS4_MI50_SHORT17",mode,1);p.try_short_seqs17();
        assert(live.empty() && p.sqs.size()==8);
    }
    setenv("DS4_MI50_SHORT17","1",1);
    p.pipe_ok=false; p.try_short_seqs17(); p.pipe_ok=true;
    p.g.win=512; p.try_short_seqs17(); p.g.win=128;
    p.L[3].nm=2; p.try_short_seqs17(); p.L[3].nm=1;
    p.srcs[0].ratio=0; p.try_short_seqs17(); p.srcs[0].ratio=1;
    available=160u<<20; p.try_short_seqs17(); available=195u<<20;
    bad_arch=3; p.try_short_seqs17(); bad_arch=-1;
    assert(live.empty() && p.sqs.size()==8);
    for (int di=0;di<4;di++) {
        for (bool sync:{false,true}) {
            if (sync) bad_sync=di; else oom=di;
            p.try_short_seqs17();
            assert(live.empty() && p.sqs.size()==8 && p.short_seq_count()==0);
            for(auto& d:p.devs) assert(d.allocs.empty() && d.caches==17 && d.scratch==9);
            bad_sync=oom=-1;
        }
    }
    p.try_short_seqs17();
    assert(p.seq_count()==8 && p.o.seqs==8 && p.short_seq_count()==2 && live.size()==4);
    assert(p.seq_capacity(0)==262144 && p.seq_capacity(7)==262144);
    assert(p.seq_capacity(8)==288 && p.seq_capacity(9)==288);
    assert(!p.short_seq(7) && !p.short_seq(10) && !p.short_seq(-1));
    for (int di=0;di<4;di++) {
        auto& mem=p.short_slabs[di];
        assert(p.devs[di].caches==17+2*mem.stride && mem.stride%256==0);
        for (int s=8;s<10;s++) {
            auto& q=p.sqs[s];
            auto* start=mem.base+(s-8)*mem.stride;
            size_t used=0;
            auto take=[&](void* v,size_t bytes) {assert(v==start+used);used+=align256(bytes);};
            for (int l=di*10;l<di*10+10;l++) {
                take(q.win[l],128*528);
                if (l%2) {take(q.c_kv[l],128*512*4);take(q.c_score[l],128*512*4);}
                else assert(!q.c_kv[l] && !q.c_score[l]);
            }
            for (int j=0;j<4;j++) {
                int R=p.srcs[j].ratio,rows=1+(288+R-1)/R;
                if (j!=di) take(q.ckv[j][di],rows*288); else assert(!q.ckv[j][di]);
                if ((j+1)%4!=di) take(q.ik[j][di],rows*80); else assert(!q.ik[j][di]);
            }
            assert(used==mem.stride);
            std::memset(start,s,used);
        }
    }
    p.pos=120000; p.toks={3,4}; p.ctoks={8,9}; p.slot_held=true;
    p.mark_clock=20; p.ck[0].pos=17; p.long_resume16.next=120000;
    assert(!p.reset_short_seq(0,err) && !p.reset_short_seq(8,err));
    p.seq_bind(8);
    assert(p.sq_bound==8 && p.seq_pos(0)==120000 && p.seq_tokens(0)[0]==3);
    p.toks={1};p.ctoks={2};p.pos=1;p.slot_held=true;p.mark_clock=8;p.ck[1].pos=4;
    p.pipe_active=true;p.seq_bind(9);assert(!p.reset_short_seq(8,err));p.pipe_active=false;
    assert(p.sq_bound==8 && !p.reset_short_seq(9,err) && p.reset_short_seq(8,err));
    assert(!p.pos && p.toks.empty() && p.ctoks.empty() && !p.slot_held && !p.mark_clock && p.ck[1].pos==-1);
    for(auto& mem:p.short_slabs) for(size_t i=0;i<mem.stride;i++)
        assert(!mem.base[i] && mem.base[mem.stride+i]==9);
    int tok=1;
    assert(!p.guarded_feed(&tok,289,1,0,err) && !p.guarded_feed(&tok,288,2,0,err));
    assert(!p.guarded_feed(&tok,2,1,1,err) && !p.guarded_feed(nullptr,1,1,0,err));
    assert(p.guarded_feed(&tok,287,0,0,err) && p.guarded_feed(&tok,1,1,0,err));
    assert(!p.guarded_feed(&tok,1,1,0,err) && p.pos==288);
    p.seq_bind(9);assert(p.seq_pos(8)==288 && p.seq_pos(9)==0);
    for(int i=0;i<40;i++) assert(p.L[i].win==p.sqs[9].win[i]);
    for(int j=0;j<4;j++) assert(p.srcs[j].ckv==p.sqs[9].ckv[j] && p.srcs[j].ik==p.sqs[9].ik[j]);
    p.seq_bind(0);assert(p.pos==120000 && p.toks[1]==4 && p.ctoks[1]==9 && p.ck[0].pos==17);
    assert(p.slot_held && p.mark_clock==20 && p.long_resume16.next==120000 && p.L[1].win==&p.ring);
    p.seq_bind(9);bad_sync=1;assert(!p.reset_short_seq(9,err) && p.gpu_dirty(err));bad_sync=-1;
    assert(!p.reset_short_seq(9,err));
#endif
}
"""


class GuestMemory(unittest.TestCase):
    def test_allocator(self):
        body = "\n".join((
            part("    struct Check {", "    // flow_layer splits sums"),
            part("    struct SeqState {", "    std::vector<int> mrows;"),
            part("    template <class T>\n    bool dalloc(", "    static Layer& member("),
            part("    void init_seq_buffers(", "    bool alloc_seqs("),
            part("    static constexpr int kShortRows17", "    bool reset_checked("),
        ))
        feed = part("    if (p.short_seq(p.sq_bound)) {", '    if (ds4_dbg("DS4_DBG_CHUNK"))')
        code = STUBS.replace("@BODY@", body).replace("@FEED@", feed) + TESTS
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "short"
            for flags in ([], ["-DSTRATA_USE_HIP", "-DSTRATA_EXPERIMENTAL_GFX906"]):
                subprocess.run([os.environ.get("CXX","g++"), "-std=c++17", "-O1", "-Wall", "-Wextra",
                                "-Werror", "-fsanitize=undefined", "-fno-sanitize-recover=all",
                                "-I", ROOT, *flags, "-x", "c++", "-", "-o", exe], input=code, text=True, check=True)
                subprocess.run([exe], check=True)

    def test_entry_points(self):
        for guard in ("pos + T > seq_capacity(sq_bound)", "seq_pos(sv[i]) + lens[i] > seq_capacity(sv[i])",
                      "q.pos > seq_capacity(sv[i]) - width - (prefix ? 1 : 0)",
                      "s >= seq_count() || !ids[i]", "short_seq(sq_bound) ||"):
            self.assertIn(guard, MODEL)
        for method in ("feed_mark", "feed_marks", "slot_save", "slot_load", "restore", "checkpoint", "mark", "pin"):
            start = MODEL.index("Model::" + method + "(")
            self.assertIn("short_seq(", MODEL[start:MODEL.index("\n}", start)])
        self.assertLess(MODEL.index("if (!alloc_seqs(err))"), MODEL.index("try_short_seqs17();"))
        self.assertLess(MODEL.index("if (defer_long16 &&"), MODEL.index("try_short_seqs17();"))


if __name__ == "__main__":
    unittest.main()
