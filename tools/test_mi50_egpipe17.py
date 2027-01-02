#!/usr/bin/env python3
"""Exercise the actual compact cache and DMA slot ordering with delayed synthetic reads."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "engine/src/dsv41_mi50"


def section(s,a,b):
    start=s.index(a)
    return s[start:s.index(b,start)]
def source(s):
    mock=(ROOT/"tools/test_mi50_engram17.py").read_text(encoding="utf-8")
    model=section(mock, "static bool ds4_dbg", "    struct FakeIo {")
    model=model.replace("int eg_ngram = 4","bool gguf = true; int eg_layers = 2, eg_ngram = 4")
    f=s[s.index("    bool run_dev_chunks("):]
    assert f.index("if (!chunk_go(k))")<f.index("egp->admit(k)")<f.index("prompt_poll();")<f.index("egp->collect()")<f.index("if (!run_layer(")
    assert "if (nr == 1 && (!decode || side)) r.egpipe17n = eg_policy17n(r);" in s
    assert "CK(cudaEventRecord(c.eg_ev[slot], s));" in s
    return (TEST.replace("@IO@",model+section(s,"    void eg_issue(int64_t","    void eg_stats()")+section(s,"    void engram_rows(int64_t","    // ---- the CPU lane:"))
      .replace("@EG@",section(s,"    // EGPIPE17N:","    // layer L0 over chunk k per"))
      .replace("@INIT@",section(f,"        auto read_eg =", "        for (int k = 0; k < nk; ++k) {"))
      .replace("@ADMIT@",section(f,"            if (egp) egp->admit(k);","            WinPlan wp;"))
      .replace("@JOIN@",section(f,"                if (egp && L0.eg >= 0)","                if (!run_layer("))
      .replace("@LOG@",section(f,"        if (run.egpipe17n && !egs.empty()", "#if defined(STRATA_EXPERIMENTAL_GFX906)")))
TEST=r"""
#include "ds4_engram_io.hpp"
#include "ds4_prompt_gate.hpp"
#include "ds4_egpipe17.hpp"
#include <cassert>
#include <future>
#include <functional>
#include <unordered_set>
#include <sys/mman.h>
#include <unistd.h>
using namespace strata::ds4;
static double now_ms(){return now_ns()*1e-6;}
static uint64_t avail=4ull<<30;
uint64_t ram_avail(bool x){assert(x);return avail;}
static constexpr size_t stride=24*264, table_bytes=24*97*144;
static size_t extent=2*table_bytes;
static std::mutex trace_mu;
static std::vector<off_t> trace;
static bool delay=false;
static bool force_pending=false;
static std::atomic<bool> release_first{false};
static int stall=0;
static std::atomic<int> entered{0}, finished{0};
extern "C" ssize_t __real_pread(int,void*,size_t,off_t);
extern "C" ssize_t __wrap_pread(int f,void* p,size_t n,off_t o){
    assert(n==144 && o%144==0 && size_t(o)<extent);
    {std::lock_guard<std::mutex> lock(trace_mu);trace.push_back(o);}
    if (delay && !entered.fetch_add(1)) {
        if(force_pending)while(!release_first.load())std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(stall));
        ++finished;
    }
    return __real_pread(f,p,n,o);
}
static const int cudaSuccess=0;
struct Event {
    std::future<void> dma;
    int recorded=-1, syncs=0;
    bool broken=false;
    void copy(uint8_t* src,size_t len,int k) {
        assert(!dma.valid() && (recorded<0 || k==recorded+2));
        recorded=k;
        // Imitate in-place compaction and an asynchronous copy relying on the slot.
        src[0]^=123;
        std::vector<uint8_t> expected(src,src+len);
        dma=std::async(std::launch::async,[src,expected]{
            std::this_thread::sleep_for(std::chrono::microseconds(400));
            assert(!memcmp(src,expected.data(),expected.size()));
        });
    }
    void drain(){if(dma.valid())dma.get();}
};
static bool fail_bind=false;
static int cudaSetDevice(int id){assert(id==0||id==1);return fail_bind;}
static int cudaEventSynchronize(Event* e){
    assert(e->dma.valid()&&e->recorded>=0);
    ++e->syncs;e->drain();return e->broken;
}
struct Layer{int eg=-1,dev=0,nm=1;bool mtp=false;};
struct Run{
    int egpipe17n=0,yoco=-1,prompt_seq=0;
    bool allow_chunk=true;
    std::atomic<bool>* failed=nullptr;
    std::vector<int> T;
    std::vector<int64_t> p0;
};
struct Chunk{
    Event ev[2]; Event* eg_ev[2]={&ev[0],&ev[1]};
    int C=4096;
    bool has_eg=true;
    std::vector<uint8_t> v[2];
    uint8_t* eg_host[2]{};
    Chunk(){for(int i=0;i<2;++i){v[i].resize(2*64*stride,0x55);eg_host[i]=v[i].data();}}
    void drain(){for(auto& e:ev)e.drain();}
};
@IO@
    EgReader eg_io;
    std::vector<Layer> L=std::vector<Layer>(40);
    Chunk data[2]; Chunk* chunks[2]={&data[0],&data[1]};
    std::mutex prof_mu;
    struct {double engram_ms=0;} st;
    std::vector<uint8_t> results[2];
    std::atomic<bool> park_done[2]{};
    ModelHarness(int fd) {
        eg_fmt={2,2};eg_compact=true;eg_cache.init(14913080,144,true);
        g.eg_layers={1,14};
        pk.eg_mult={3,17,5,7,9,13,7,5};
        pk.eg_primes.assign(48,97);
        for(int i=0;i<48;++i)pk.eg_off.push_back(97*(i%24));
        for(int i=0;i<2;++i){
            int il=g.eg_layers[i];L[il].dev=L[il].eg=i;
            pk.names.push_back("layers."+std::to_string(il)+".engram.embed.weight");
            pk.tensors.push_back(Tensor{0,table_bytes*i});
        }
        sqs.resize(1);
        for(int t=0;t<4096;++t)sqs[0].ctoks.push_back((t%167==0)?-1:(t%13<4?7:t*11%997));
        eg_io.start({"/proc/self/fd/"+std::to_string(fd)},4);
    }
@EG@
    bool stage(int di,const Run& run,int stop=-1,int error=-1,bool park=false) {
        struct {int id,mi;} d{di,0};
        std::vector<int> egs{di};
        std::string err;
        auto& c=data[di];int nk=run.T.size();
        const size_t eg_per=stride;
@INIT@
        for(int k=0;k<nk;++k){
            if (k==stop) return true;
@ADMIT@
            if(k==error)return false;
            if(delay&&!k){
                if(run.egpipe17n==1){
                    while(!entered.load()) std::this_thread::yield();
                    if(force_pending)assert(!finished);
                } else assert(finished==1);
                std::this_thread::sleep_for(std::chrono::milliseconds(stall*2/3));
                release_first=true;
            }
            if(park && !k){
                assert(active_prompt_park);
                assert(active_prompt_gate);
                while(!park_done[di].load()){prompt_poll();std::this_thread::yield();}
            }
            auto& L0=L[g.eg_layers[di]];
@JOIN@
            if(delay&&!k)assert(finished==1);
            auto* p=c.eg_host[k%2]+di*c.C*stride;
            auto& v=results[di];
            for(int t=0;t<run.T[k];++t)
                for(int h=0;h<24;++h){
                    auto* r=p+t*stride+h*256;
                    v.insert(v.end(),r,r+144);
                }
            c.eg_ev[k%2]->copy(p,run.T[k]*stride,k);
        }
@LOG@
        return true;
    }
    void guard(Run r){
        r.T.assign(64,4096);setenv("DS4_MI50_EGPIPE17","1",1);assert(eg_policy17n(r)==1);
        r.T.assign(8,4096);assert(eg_policy17n(r)==1);
        setenv("DS4_MI50_EGPIPE17","2",1);assert(eg_policy17n(r)==2);
        for(auto v:{"0","", "2x","11","-1","3"}){setenv("DS4_MI50_EGPIPE17",v,1);assert(!eg_policy17n(r));}
        unsetenv("DS4_MI50_EGPIPE17");assert(!eg_policy17n(r));setenv("DS4_MI50_EGPIPE17","1",1);
        r.T[0]=4095;assert(!eg_policy17n(r));r.T[0]=4097;assert(!eg_policy17n(r));r.T[0]=4096;
        r.T.assign(65,4096);assert(!eg_policy17n(r));r.T.assign(64,4096);
        for(auto v:{0ull,~0ull,1ull<<30}){avail=v;assert(!eg_policy17n(r));}
        avail=4ull<<30;
        eg_fmt[1]=1;assert(!eg_policy17n(r));eg_fmt[1]=2;
        r.yoco=1;assert(!eg_policy17n(r));r.yoco=-1;
        r.prompt_seq=-1;assert(!eg_policy17n(r));r.prompt_seq=0;
        L[14].dev=0;assert(!eg_policy17n(r));L[14].dev=1;
        data[1].eg_host[1]=nullptr;assert(!eg_policy17n(r));data[1].eg_host[1]=data[1].v[1].data();
        data[1].C=4095;assert(!eg_policy17n(r));
        data[1].C=4096;assert(eg_policy17n(r)==1);
        eg_cache.init(12000000,144,true);assert(!eg_policy17n(r));
    }
};
struct Outcome{std::vector<uint8_t> payload;std::vector<off_t> offsets;};
int main(){
    {
        std::atomic<bool> failed{false};
        EgPipeline17n reader;
        reader.start(1,failed,[](int)->bool{throw std::runtime_error("worker error");});
        reader.admit(0);
        assert(!reader.collect() && failed);
    }
    // Failed peer or local slot: do not park into a side decode on bad rows.
    for (bool peer : {false,true}) {
        int parks=0,reads=0;
        std::atomic<bool> failed{peer};
        std::function<void()> park=[&]{++parks;};
        active_prompt_park=&park;
        {
            EgPipeline17n reader;
            reader.start(2,failed,[&](int k){++reads;return false;});
            reader.admit(0);
            (*active_prompt_park)();
            assert(!reader.collect() && failed && parks==0);
        }
        assert(active_prompt_park==&park && reads==!peer);
        active_prompt_park=nullptr;
    }
    {
        std::atomic<bool> failed{false};
        std::atomic<int> reads{0};
        std::promise<void> start,release;
        auto allow=release.get_future();
        EgPipeline17n reader;
        reader.start(4,failed,[&](int k){
            ++reads;
            if (!k) {start.set_value(); allow.wait();}
            return true;
        });
        reader.admit(0);
        start.get_future().wait();
        failed=true;
        release.set_value();
        reader.admit(1);
        assert(!reader.collect() && reads==1);
    }
    int fd=memfd_create("synthetic",0);assert(fd>=0);
    std::vector<uint8_t> weights(2*table_bytes);
    for(size_t i=0;i<weights.size();++i)weights[i]=model_byte(i/144,i%144);
    assert(write(fd,weights.data(),weights.size())==ssize_t(weights.size()));
    std::atomic<bool> failed{false};
    Run r;r.failed=&failed;
    for(int k=0;k<15;++k){r.T.push_back(k==14?5:37);r.p0.push_back(37*k);}
    {ModelHarness m(fd);m.guard(r);}
    auto test=[&](int mode,bool both,int stop,int error,bool bad,bool parked){
        trace.clear();release_first=false;failed=false;entered=0;finished=0;r.egpipe17n=mode;
        ModelHarness m(fd);for(auto& c:m.data){c.C=64;c.ev[0].broken=bad;}
        std::atomic<int> parked_count{0};
        auto stage=[&](int di){
            std::function<void()> park=[&]{
                ++parked_count;
                assert(m.eg_rows_n>0);
                {std::lock_guard<std::mutex> l(m.eg_cache_mu);
                 assert(m.eg_cache.size()>0);}

                if(delay)assert(finished);
            };
            PromptGate gate(1);
            std::thread controller;
            if(parked){
                active_prompt_park=&park;
                active_prompt_gate=&gate;
                m.park_done[di]=false;
                controller=std::thread([&]{
                    assert(gate.pause());
                    m.park_done[di]=true;
                    gate.resume();
                });
            }
            bool ok=m.stage(di,r,stop,error,parked);
            if(parked){
                gate.depart();controller.join();
                assert(active_prompt_park==&park);
                active_prompt_gate=nullptr;
            }
            active_prompt_park=nullptr;
            assert(ok==(!bad&&!fail_bind&&error<0));
            m.data[di].drain();
        };
        double t0=now_ms();
        std::thread a(stage,0),b;if(both)b=std::thread(stage,1);
        a.join();if(b.joinable())b.join();
        assert(failed==(bad||fail_bind));
        if(parked)assert(parked_count==1+both);
        if(delay)printf("mode=%d mock_wall_ms=%.2f mock_wait_ms=%.2f\n",mode,now_ms()-t0,m.st.engram_ms);
        assert(trace.size()==size_t(m.eg_reads_n));
        const int hi=stop>=0?stop+1:error>=0?error+2:bad?2:fail_bind?0:15;
        assert(m.eg_rows_n<=int64_t(hi)*37*24*(1+both));
        if(!bad&&!fail_bind&&stop<0&&error<0){
            assert(m.data[0].ev[0].syncs+m.data[0].ev[1].syncs==13);
            assert(m.results[0].size()==(37*14+5)*24*144);
        }
        if(!bad&&!fail_bind&&stop<0&&error<0&&both&&m.eg_cache.size()==trace.size()){
            const auto before=trace.size();const auto bytes=m.results[0];
            m.results[0].clear();m.results[1].clear();
            for(auto& c:m.data)for(auto& e:c.ev)e.recorded=-1;
            auto w=m.st.engram_ms;double t=now_ms();
            stage(0);stage(1);assert(before==trace.size()&&bytes==m.results[0]);
            printf("warm mode=%d ms=%.2f wait=%.2f added_reads=0\n",mode,now_ms()-t,m.st.engram_ms-w);
        }
        m.results[0].insert(m.results[0].end(),m.results[1].begin(),m.results[1].end());
        std::sort(trace.begin(),trace.end());
        return Outcome{std::move(m.results[0]),trace};
    };
    auto full=[&](int mode){return test(mode,true,-1,-1,false,true);};
    for(int i=0;i<2;++i){
        auto a=full(0),b=full(1),c=full(2);
        assert(a.offsets==b.offsets&&a.payload==b.payload&&b.offsets==c.offsets&&b.payload==c.payload);
        if(!i)assert(std::adjacent_find(a.offsets.begin(),a.offsets.end())==a.offsets.end());
        printf("short_file=%d pread=%zu payload=%zu\n",i,a.offsets.size(),a.payload.size());
        if(i==0)assert(ftruncate(fd,table_bytes+table_bytes/2)==0);
    }
    for(int k=0;k<15;++k){
        test(1,true,k,-1,false,false);
        test(1,true,-1,k,false,false);
    }
    test(1,false,-1,-1,true,false);
    fail_bind=true;test(1,false,-1,-1,false,false);fail_bind=false;
    stall=60;delay=true;
    for(int i=0;i<3;++i)for(int mode:{2,1})test(mode,false,-1,-1,false,false);
    force_pending=true;
    test(1,false,-1,-1,false,true);
    if(std::getenv("EG17N_LONG")){
        delay=force_pending=false;
        constexpr int N=32768, C=3049;
        extent=size_t(N)*24*144;
        weights.resize(extent);
        for(size_t i=0;i<extent;++i)weights[i]=model_byte(i/144,i%144);
        assert(pwrite(fd,weights.data(),extent,0)==ssize_t(extent));
        std::vector<uint8_t>().swap(weights);
        r.T.clear();r.p0.clear();
        for(int p=0;p<N;p+=C){r.T.push_back(std::min(C,N-p));r.p0.push_back(p);}
        std::vector<uint8_t> ref;
        for(int mode:{2,1}){
            ModelHarness m(fd);
            trace.clear();
            auto& c=m.data[0];c.C=C;
            for(int i=0;i<2;++i){
                c.v[i].resize(2*C*stride,0x55);
                c.eg_host[i]=c.v[i].data();
            }
            m.pk.eg_mult={1,0,0,0,1,0,0,0};
            m.pk.eg_primes.assign(48,32771);
            for(int i=0;i<48;++i)m.pk.eg_off[i]=N*(i%24);
            m.sqs[0].ctoks.resize(N);for(int i=0;i<N;++i)m.sqs[0].ctoks[i]=i;
            m.results[0].reserve(extent);
            setenv("DS4_MI50_EGPIPE17",mode==1?"1":"2",1);
            setenv("DS4_FLOW_STATS","1",1);
            r.egpipe17n=m.eg_policy17n(r);assert(r.egpipe17n==mode);
            double t=now_ms();assert(m.stage(0,r));c.drain();
            assert(trace.size()==N*24 && m.eg_reads_n==N*24 && m.results[0].size()==extent);
            printf("long mode=%d pread=%zu payload=%zu wall_ms=%.2f\n",mode,trace.size(),extent,now_ms()-t);
            std::sort(trace.begin(),trace.end());
            for(int i=0;i<N*24;++i)assert(trace[i]==off_t(i)*144);
            if(mode==2)ref=std::move(m.results[0]);else assert(m.results[0]==ref);
        }
    }
    close(fd);
}
"""


@unittest.skipUnless(sys.platform == "linux", "requires Linux memfd and pread")
class EngramPipeline(unittest.TestCase):
    def test_pipeline(self):
        cxx = os.environ.get("CXX", "g++")
        if not shutil.which(cxx):
            self.skipTest("C++17 compiler unavailable")
        flags = ["-std=c++17", "-pthread", "-O1", "-DSTRATA_USE_HIP", "-DSTRATA_EXPERIMENTAL_GFX906",
                 "-Wl,--wrap=pread", "-I", str(SRC), "-I", str(ROOT / "engine/include")]
        if os.environ.get("UBSAN") == "1":
            flags.extend(["-fsanitize=undefined", "-fno-sanitize-recover=all"])
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root)
            cpp = dest / "test.cpp"
            cpp.write_text(source((SRC / "ds4_model.cu").read_text(encoding="utf-8")), encoding="utf-8")
            subprocess.run([cxx, *flags, str(cpp), "-o", str(dest / "test")], check=True)
            subprocess.run([str(dest / "test")], cwd=root, check=True, timeout=60)


if __name__ == "__main__":
    unittest.main()
