#!/usr/bin/env python3
"""Exercise the MI50 compact prefix pipeline and causal windows with a host device stub."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"


def program(src):
    def part(a, b):
        i = src.index(a)
        return src[i:src.index(b, i)]

    def method(a):
        return part(a, "\n    }\n") + "\n    }\n"

    return (HEAD + part("struct WinPlan {", "// the batched multi-conversation")
            + STUB + part("    static constexpr int kShortRows17 =", "#if defined(STRATA_USE_HIP)")
            + part("    enum class PipeSlotState", "    x3::Mat head;")
            + method("    bool gpu_dirty(std::string& err) const")
            + method("    void plan_window(")
            + method("    bool head_rows_dev(")
            + method("    bool multi_put(")
            + method("    bool multi_get(")
            + part("    bool can_pipe_multi() const", "    bool logits(std::vector<float>& out)")
            + DRIVER.replace("@BATCH@", part("        if (batch)\n            for (int t = 0; t < T && batch;",
                                            "        if (batch && l.ix_src"))
                    .replace("@CAUSAL@", part("            const int first = (int) std::max<int64_t>(g.win - p0, t + 1);",
                                              "        const void* ckv = nullptr;"))
            + part("bool Model::can_pipe_multi()", "void Model::reset()")
            + TEST)


HEAD = r"""
#include "ds4_model.hpp"
#include <cassert>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <iostream>

using cudaStream_t = void*;
using cudaEvent_t = void*;
using cudaError_t = int;
constexpr int cudaSuccess=0, cudaMemcpyDeviceToHost=1, cudaMemcpyDeviceToDevice=2;
int sync_fail=0, record_fail=0, sample_calls=0;
int cudaSetDevice(int) {return 0;}
int cudaEventRecord(void*,void*) {return record_fail;}
int cudaEventSynchronize(void*) {return sync_fail;}
int cudaStreamSynchronize(void*) {return 0;}
int cudaMemcpyAsync(void* a,const void* b,size_t n,int,void*) {std::memcpy(a,b,n);return 0;}
const char* cudaGetErrorString(int) {return "mock failure";}
#define CK(x) do { if ((x)!=0) return false; } while(0)
namespace strata::dsv41k {
struct SamplerParams {
    float temperature,top_p,min_p;
    int top_k;
    bool greedy;
    uint64_t seed,counter;
};
void sample_tokens(const float*,int n,int,const int*,int,const SamplerParams&,int* out,void*) {
    ++sample_calls; std::fill_n(out,n,4);
}
}
namespace strata::ds4 {
constexpr int kWin=16, kMaxL=64, kSnapN=8, kPipeSlots=4, kPenCap=128;
"""
STUB = r"""
struct Model::Impl {
    struct G {
        int vocab=32,dim=4,hc=4,nl=3,n_mtp=0,win=128,ix_topk=512,cand_blk=16,cand_topk=32;
        float eps=1e-6f; bool glm5=false;
    } g;
    struct OptionsMock { bool expert_cache=false; int max_context=2048; } o;
    struct Layer {
        int rc_n=0,ratio=1,src=0,ik_src=0,dev=0;
        bool dense=false,ix_src=true,cand_src=false,kv_src=true,owns_k=true,mtp=false;
    };
    Layer L[3]{};
    struct Group {std::vector<int> mem{0};};
    std::vector<Group> groups=std::vector<Group>(4);
    struct SeqState {
        int64_t pos=0;
        bool slot_held=false;
        std::vector<int32_t> toks,ctoks;
        uint8_t kv[2][289]{},key[2][289]{};
        uint8_t* ckv[1][2]={{kv[0],kv[1]}};
        uint8_t* ik[1][2]={{key[0],key[1]}};
    };
    std::vector<SeqState> sqs=std::vector<SeqState>(10);
    struct Dev {
        int id=0,mi=0,xcnt=0;
        bool direct_multi=true;
        void* st=nullptr;
        int tok[kWin]{};
        float logits[kWin*32]{}, h[kWin*16]{},pre[kWin*8]{},norm_w[4]{},x[kWin*4]{};
        uint8_t mstage[2*kWin]{};
    };
    std::vector<Dev> devs=std::vector<Dev>(4);
    struct Xfer {const void* src[4]; void* dst[4]; size_t bytes[4]; int n=0;};
    struct Src {
        int ratio=1;
        bool remote=true;
        unsigned x_prev[kPipeSlots]{},x_ack[kPipeSlots*4*32]{};
        uint8_t bytes[kPipeSlots][kWin*2]{};
        void* ckv[2]={this,this};
        void* ik[2]={this,this};
        std::vector<int> readers{1};
        uint8_t* stage(int j) {return bytes[j];}
        int flag(int j) {return j;}
    } srcs[1];
    static int ckv_rb(){return 1;}
    static int ik_rb(){return 1;}
    static int x_cap(){return kWin;}
    int waits=0;
    void wait_flags(unsigned*,int,int,unsigned,void*){++waits;}
    void xfer_get(const Xfer& x,int,unsigned,void*) {
        for(int i=0;i<x.n;i++)std::memcpy(x.dst[i],x.src[i],x.bytes[i]);
    }
    void xfer_put(const Xfer& x,int slot,unsigned win,int,void* st){xfer_get(x,slot,win,st);}
    struct Pk {
        int eg_vocab=16,eg_ngram=4,eg_heads=1,eg_hd=32,eg_layers=1;
        int eg_map[16]{};
    } pk;
    struct EgBatch {bool live=false;};
    EgBatch batches[kPipeSlots]{};
    EgBatch* eg_pipe[kPipeSlots][1]{};
    size_t eg_cap=kWin;
    uint8_t h_eg[kWin*99]{};
    uint16_t h_emb[kWin*4]{},embed_pinned[32*4]{};
    struct Worker {
        template<class F> void submit(F f){f();}
        void wait(){}
    } worker;
    std::vector<Worker*> workers=std::vector<Worker*>(4,&worker);
    std::vector<int> imgs,toks; Stats st{};
    bool prof_window=true,spec_win=true,logits_all=true;
    bool store=false,ln_win=false,sync_decode=false,non_bos_guard=true;
    void* trace_f=nullptr;
    int n_logits=0,head_dev=3,pen_n=0,async_max_t=1,bos_tok=1;
    int *d_pen=&pen_n,*h_pen=&pen_n;
    std::atomic<int> ahead_mode{0};
    unsigned win_seq=0;
    int cur_topk_n[kWin]{},cur_cand_n[kWin]{};
    int issue=0,settled=0,abandoned=0,published=0,head_calls=0,head_count=0,fail_gpu=-1;
    std::string gpu_reset_err_;
    bool halloc(int*&,size_t,std::string&){return false;}
    bool dalloc(Dev&,int*&,size_t,std::string&){return false;}
    void seq_park(){}
    void seq_unpark(){}
    void cache_tick(int n){settled+=n;}
    bool in_image(int64_t)const{return false;}
    bool can_bypass_mailbox(const Layer&)const{return false;}
    unsigned alloc_seq(int i){return i+1;}
    void wait_ring_room(int i){assert(i==g.nl);}
    void publish_seqs(){++published;}
    void abandon_seqs(const WinPlan&){++abandoned;}
    void eg_finish(EgBatch& e){e.live=false;}
    void eg_issue(int p,int n,int li,uint8_t* dst,EgBatch& e,const WinPlan* w) {
        assert(p==0 && li==0 && n==w->nrow && !e.live && &e==eg_pipe[w->pipe_slot][0]);
        assert(dst==h_eg+w->r0*99);
        ++issue;e.live=true;
        for(int t=0;t<n;t++){
            auto& q=sqs.at(w->rseq[t]);int j=int(w->rpos[t]);
            for(int k=0;k<4;k++)dst[t*99+k]=j<k?255:q.ctoks.at(j-k);
        }
    }
    template<class... A> const int* pen_rows(A...){return nullptr;}
    void hc_pre_norm(float*,float*,float*,int,int,int,float,float*,void*){}
    bool head_share(Dev&,int,float*,int rows,std::string&,bool,int offset){
        ++head_calls;head_count+=rows;assert(offset+rows<=kWin);return true;
    }
"""
DRIVER = r"""
    Impl() {
        L[1].ratio=4;L[2].ratio=128;g.eps=1e-6f;
        short_slabs[0].base=h_eg;
        for(int i=0;i<16;i++)pk.eg_map[i]=i+10;
        for(int i=0;i<128;i++)embed_pinned[i]=100+i;
        sample_st=this;
        for(int i=0;i<4;i++){pipe_ev[i]=this;eg_pipe[i][0]=batches+i;}
    }
    void setpos(int seq,int p) {
        auto& q=sqs[seq];q.pos=p;q.toks.assign(p,2);q.ctoks.assign(p,12);
    }
    void causal(int64_t p0,int T) {
        Layer l;
        struct AR { int win0[kWin],nwin[kWin],nsel[kWin]; } ar{};
        for(int t=0;t<T;t++){
            (void)l;
@CAUSAL@
        for(int t=0;t<T;t++){
            assert(ar.win0[t]+ar.nwin[t]==g.win+t+1);
            assert(ar.nwin[t]==std::min<int64_t>(g.win,p0+t+1));
        }
    }
    bool run_dev(int di,int p,int T,const WinPlan& wp,std::string& err) {
        assert(!p && T==wp.nrow && wp.r0+T<=kWin && wp.eg_slot==wp.pipe_slot && wp.par && wp.async);
        assert(wp.win==win_seq && wp.rtok==nullptr && published==int(win_seq));
        if(di==fail_gpu)return false;
        bool batch=T>1;
@BATCH@
        for(int t=0;t<T;){
            auto& q=sqs[wp.rseq[t]];
            int u=t;
            for(;u<T && wp.rseq[u]==wp.rseq[t];u++){
                assert(wp.rpos[u]==q.pos+u-t);
                int pos=int(wp.rpos[u]);
                assert(h_emb[4*(wp.r0+u)]==100+4*q.toks.at(pos));
                assert(h_eg[(wp.r0+u)*99]==q.ctoks.at(pos));
                if(pos)assert(h_eg[(wp.r0+u)*99+1]==q.ctoks.at(pos-1));
                assert(bool(wp.bos&(1u<<u))==(q.toks.at(pos)==1));
                for(int l=0;l<3;l++)assert(wp.topk[l][u]==(pos+1)/L[l].ratio);
            }
            if(u-t>1)assert(!batch);
            causal(q.pos,u-t);
            t=u;
        }
        if(di==head_dev)return head_rows_dev(di,T,wp.head_rows,wp.r0,err);
        return true;
    }
};
""".replace("g.eps=1e-6f;", "")

TEST = r"""
} // namespace strata::ds4
using namespace strata::ds4;
int main() {
    using M=Model::Impl;
    std::string err;
    int a[]={0,1}, sv[]={9,8}, bad[]={8,8}, tk[]={1,3,17,31,2,1,30,6};
    auto mode=[](const char* v){setenv("DS4_MI50_PREFIX17",v,1);};
    M m;
    assert(m.pipe_multi_enter(err));
    unsetenv("DS4_MI50_PREFIX17");
    assert(!m.prefix17_width());
    for(const char* x:{"","0","1","04","4 ","3","-2","8","40"}) {
        mode(x);assert(!m.prefix17_width());
        assert(!m.step_prefix17_begin(1,8,sv,tk,2,1,err));
    }
    mode("4");
#if !defined(STRATA_USE_HIP) || !defined(STRATA_EXPERIMENTAL_GFX906)
    assert(!m.prefix17_width() && !m.step_prefix17_begin(1,8,sv,tk,2,2,err));
    assert(!m.issue && m.pipe_multi_leave(err));
    std::cout<<"inactive build OK\n";return 0;
#endif
    assert(m.prefix17_width()==4);
    m.g.glm5=true;assert(!m.prefix17_width());m.g.glm5=false;
    m.g.n_mtp=1;assert(!m.prefix17_width());m.g.n_mtp=0;
    m.short_slabs[0].base=nullptr;assert(!m.prefix17_width());m.short_slabs[0].base=m.h_eg;
    auto begin=[&](int n,int w,int r=8){return m.step_prefix17_begin(1,r,sv,tk,n,w,err);};
    for(int w:{INT_MIN,-1,0,3,5,8,INT_MAX})assert(!begin(1,w));
    for(int n:{-1,0,3,INT_MAX})assert(!begin(n,4));
    for(int r:{-1,9,INT_MAX})assert(!begin(2,4,r));
    for(int* ids:{a,bad,static_cast<int*>(nullptr)})assert(!m.step_prefix17_begin(1,8,ids,tk,2,4,err));
    assert(!m.step_prefix17_begin(1,8,sv,nullptr,2,4,err));
    tk[7]=32;assert(!begin(2,4));tk[7]=6;
    m.sqs[8].slot_held=true;assert(!begin(2,4));m.sqs[8].slot_held=false;
    m.sqs[8].ctoks.push_back(1);assert(!begin(2,4));m.sqs[8].ctoks.clear();
    mode("2");assert(m.prefix17_width()==2 && !begin(2,4));
    mode("4");m.setpos(8,284);assert(!begin(2,4) && !m.issue && m.sqs[9].toks.empty());
    m.setpos(8,283);assert(begin(2,4) && m.step_multi_finish(1,err));
    assert(m.pipe_multi_release(1,err) && m.step_multi_begin(1,8,sv,tk,2,err));
    assert(m.pipe_multi_leave(err) && m.sqs[8].pos==288 && m.settled==10);
    // Two adjacent prefix reservations in the four real pipeline slots.
    // The second logical row skips the first suffix's continuation row.
    mode("2");
    for(int first:{7,8})for(int w1:{1,2})for(int w2:{1,2}){
        M x;
        int other[]={2,3};
        x.setpos(8,126);x.setpos(9,255);
        assert(x.pipe_multi_enter(err));
        assert(x.step_multi_begin(0,0,a,tk,2,err));
        assert(x.step_multi_begin(1,first-2,other,tk,2,err));
        assert(x.step_prefix17_begin(2,first,sv,tk,1,w1,err));
        if(w1==2)assert(!x.step_prefix17_begin(3,first+1,sv+1,tk+2,1,w2,err));
        assert(!x.step_prefix17_begin(3,first+2,sv,tk+2,1,w2,err));
        assert(x.step_prefix17_begin(3,first+2,sv+1,tk+2,1,w2,err));
        assert(x.pipe_r0[2]==first && x.pipe_r0[3]==first+2 && x.head_count==4);
        assert(x.h_emb[4*first]==100+4*tk[0] && x.h_emb[4*(first+2)]==100+4*tk[2]);
        assert(x.h_eg[first*99]==x.sqs[9].ctoks[255] && x.h_eg[(first+2)*99]==x.sqs[8].ctoks[126]);
        assert(x.step_multi_finish(2,err) && x.step_multi_finish(3,err));
        assert(x.sqs[9].pos==255+w1 && x.sqs[8].pos==126+w2);
        assert(x.pipe_multi_release(2,err) && x.pipe_multi_release(3,err));
        assert(x.step_multi_begin(2,first,sv,tk+4,2,err));
        assert(x.pipe_multi_leave(err) && x.head_count==6 && x.settled==6+w1+w2);
        assert(x.sqs[9].pos==256+w1 && x.sqs[8].pos==127+w2);
    }
    for(int width:{1,2,4})for(int n:{1,2})for(int start:{0,126,255}){
        mode(width==4?"4":"2");
        M x;
        x.setpos(9,start);x.setpos(8,126);
        assert(!x.step_prefix17_begin(1,8,sv,tk,n,width,err));
        assert(x.pipe_multi_enter(err) && x.step_multi_begin(0,0,a,tk,2,err));
        assert(!x.step_prefix17_begin(1,1,sv,tk,n,width,err));
        assert(x.step_prefix17_begin(1,8,sv,tk,n,width,err));
        int rows=n*width;
        auto& w=x.pipe_wp[1];
        assert(x.pipe_n[1]==rows && w.nrow==rows && !w.head_rows && x.head_count==2);
        for(int t=0;t<rows;t++) {
            int id=sv[t/width],pos=(id==9?start:126)+t%width;
            assert(w.rseq[t]==id && w.rpos[t]==pos && x.pipe_sv[1][t]==id);
            assert(x.sqs[id].toks.at(pos)==tk[t] && x.sqs[id].ctoks.at(pos)==(tk[t]<16?tk[t]+10:0));
        }
        for(int R:{1,4,128})for(bool direct:{false,true}){
            M::Layer l;l.ratio=x.srcs[0].ratio=R;
            x.devs[0].direct_multi=x.devs[1].direct_multi=direct;
            for(int id:sv) {
                auto& q=x.sqs[id];
                std::memset(q.kv,0,sizeof q.kv);std::memset(q.key,0,sizeof q.key);
            }
            for(int t=0;t<rows;t++){
                auto& q=x.sqs[w.rseq[t]];int p=w.rpos[t];
                if((p+1)%R==0){q.kv[0][p/R]=11+t;q.key[0][p/R]=23+t;}
            }
            assert(x.multi_put(l,0,x.devs[0],w,err) && x.multi_get(0,1,w,err));
            for(int id:sv) {
                auto& q=x.sqs[id];
                assert(!std::memcmp(q.kv[0],q.kv[1],289) && !std::memcmp(q.key[0],q.key[1],289));
            }
        }
        int other=2;
        for(int ready:{0,1}) {
            if(ready)assert(x.step_multi_finish(1,err));
            assert(!x.step_multi_begin(2,8+rows-1,&other,tk,1,err));
            assert(!x.step_multi_begin(2,2,sv+n-1,tk,1,err));
            assert(!x.step_prefix17_begin(2,2,sv+n-1,tk,1,2,err));
            assert(x.sqs[9].pos==start+ready*width && x.sqs[8].pos==126+ready*(n-1)*width);
        }
        assert(!x.step_multi_finish(1,err) && x.st.tokens==rows && x.pipe_tokens_acc==rows && !x.settled);
        Model::PipeSample picks[8]{};int out[8]={};
        std::vector<float> logits;int old=sample_calls;
        assert(x.sample_multi_pipe(1,0,0,1,1,0,0,0)==-1 && !x.pipe_multi_logits(1,logits));
        assert(!x.sample_multi_pipe_batch(1,picks,rows,out,err) && old==sample_calls);
        assert(x.pipe_multi_release(1,err) && x.step_multi_finish(0,err));
        assert(x.sample_multi_pipe(0,0,0,1,1,0,0,0)==4 && x.pipe_multi_release(0,err));
        assert(x.step_multi_begin(1,8,sv,tk,n,err) && x.step_multi_finish(1,err));
        assert(x.pipe_multi_logits(1,logits) && logits.size()==size_t(n*32));
        assert(x.sample_multi_pipe_batch(1,picks,n,out,err) && out[0]==4);
        assert(x.pipe_multi_leave(err) && x.settled==rows+n+2 && x.head_count==n+2);
    }
    mode("4");
    for(int failure:{0,1,2}) {
        M x;x.setpos(8,126);x.setpos(9,255);
        assert(x.pipe_multi_enter(err));
        x.fail_gpu=failure==0?1:-1;record_fail=failure==1;
        bool started=x.step_prefix17_begin(1,8,sv,tk,2,4,err);
        if(failure<2) {
            assert(!started && !x.batches[1].live);
            for(int id:sv) {
                auto& q=x.sqs[id];assert(q.toks.size()==size_t(q.pos) && q.ctoks.size()==size_t(q.pos));
            }
        } else {
            sync_fail=1;
            assert(started && !x.step_multi_finish(1,err) && !x.gpu_reset_err_.empty());
            assert(!x.step_multi_begin(0,0,a,tk,2,err));
        }
        assert(x.sqs[8].pos==126 && x.sqs[9].pos==255 && !x.st.tokens && !x.settled);
    }
    std::cout<<"prefix host OK\n";
}
"""


class PrefixModelTest(unittest.TestCase):
    def test_prefix_pipeline(self):
        source = program((ROOT / "ds4_model.cu").read_text(encoding="utf-8"))
        extra = ["-fsanitize=undefined", "-fno-sanitize-recover=all"] if os.getenv("UBSAN") else []
        with tempfile.TemporaryDirectory(prefix="prefixmodel17-") as tmp:
            exe = Path(tmp) / "test"
            for flags in ([], ["-DSTRATA_USE_HIP", "-DSTRATA_EXPERIMENTAL_GFX906"]):
                with self.subTest(flags=flags):
                    subprocess.run(
                        [os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-Werror",
                         "-O1", "-I", str(ROOT), "-x", "c++", "-", *flags, "-o", str(exe), *extra],
                        input=source, text=True, check=True,
                    )
                    subprocess.run([exe], check=True)


if __name__ == "__main__":
    unittest.main()
