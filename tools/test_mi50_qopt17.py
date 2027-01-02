"""Ordered low-rank query RMSNorm + Q8 for gfx906 decode."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import mi50_qkring17 as replay
from mi50_att17 import SRC, function_body, part
from test_mi50_publish import CPU
from test_mi50_woa17 import MOCK


def source():
    sim = CPU.replace("struct Index { int x; }", "struct Index { int x, y, z; }")
    sim = sim.replace("threads == 1 || threads == 512 || threads == 1024", "threads==256")
    sim = sim.replace("blocks <= kWin", "blocks <= 512")
    # CPU compilers with -ffp-contract=off need the HIP dynamic loop's
    # per-iteration contraction made explicit, without reassociation.
    base = replay.common().split("namespace ring17 {")[0]
    line = "ss += r[j] * r[j];"
    assert base.count(line) == 1
    base = base.replace(line, "ss = fmaf(r[j], r[j], ss);")
    host = replay.HOST.replace("(1.f/std::sqrt(x))", "float(1./std::sqrt(double(x)))")
    src = replay.INCLUDES + sim + host + base + MOCK
    for name in ("ds4_woa17.inc", "ds4_qopt17.inc"):
        src += (SRC / name).read_text(encoding="utf-8")
    gg = (SRC / "ds4_gguf.cu").read_text(encoding="utf-8")
    src += "constexpr int kWarps=8; namespace x3 {constexpr int kMaxMvJobs=8;}\n"
    src += part(gg, "constexpr int kQuantItems =", "int quant_add(")
    src += STUB
    src += function_body(gg, "static void iq_job(")
    src += function_body(gg, "bool try_qopt17(")
    model = (SRC / "ds4_model.cu").read_text(encoding="utf-8")
    dispatch = part(model, "        bool wqb_ready = false;", '        dump_sub(d, "qr"')
    tail = part(model, "            if (!wqb_ready && !mv(", "\n#if")
    return src + MAIN.replace("@CALL@", dispatch).replace("@TAIL@", tail)


class Qopt17(unittest.TestCase):
    def test_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "check"
            flags = ["-fsanitize=undefined", "-fno-sanitize-recover=all"] if os.getenv("UBSAN") == "1" else []
            subprocess.run([os.environ.get("CXX", "c++"), *flags, "-std=c++17", "-O2",
                            "-ffp-contract=off", "-x", "c++", "-", "-o", str(exe)],
                           input=source(), text=True, check=True, timeout=60)
            for value in ("", "2", "1"):
                env = dict(os.environ, DS4_MI50_QOPT17=value, DS4_MI50_WOA17="0")
                env.pop("DS4_QUANT_SINGLE", None)
                subprocess.run([exe], env=env, check=True, timeout=45)
            subprocess.run([exe], env=dict(env, DS4_QUANT_SINGLE="1"), check=True, timeout=10)


STUB = r"""
#include <string>
namespace x3 {
struct Mat {int fmt=4,K=13,k=1280,n=32768; const void* raw=this;};
struct MvJob {
    const Mat* m;const float* xf;float* y;int ncol;size_t xf_cs,y_cs;
    const float* bias=nullptr;float alpha=1.f;
};
}
struct Scratch { int8_t* mq; float* md; int16_t* ms; };
Scratch sc;
Scratch* scratch(cudaStream_t){return &sc;}
size_t row_stride(const x3::Mat&){return 880;}
constexpr int kFmtGG=4,kFmtWq17=5;
static bool gemm_ok=true;
static int gems,failed,old_mv,old_finish;
void fail(const char*){++failed;}
namespace iq {
constexpr int kQ5_K=13,kPackedWq17=-17;
struct MvJob {
    const uint8_t* w;size_t ld;int type,k,n,ncol;
    const int8_t* xq;const float* xd;const int16_t* xs;
    float* y;size_t ycs;const float* bias;float alpha;
};
bool mv(const MvJob* b,int n,cudaStream_t){
    assert(n==1 && b->ld==880 && b->type==13 && b->k==1280 && b->n==32768);
    assert(b->w && b->xq==sc.mq && b->xd==sc.md && b->xs==sc.ms && b->y);
    assert(b->ycs==32768 && !b->bias && b->alpha==1.f);
    ++gems;
    return gemm_ok;
}
}
namespace gg {
"""
MAIN = r"""
}
constexpr int K=1280, Pad=32;
struct Data {
    float x[2*K+2*Pad],w[K];
    int8_t q[2*K+2*Pad];
    float d[2*K/32+2*Pad];
    int16_t sums[2*K/16+2*Pad];
};
void reference(Data& a,int T){
    Finish f;f.eps=1.e-6f;f.w=a.w;
    strata_ds4_launch(finish_kernel<false>,T,256,0,nullptr,a.x+Pad,K,(long long)K,f);
    QuantItems it{};it.n=1;
    it.k[0]=K;it.rows[0]=T;it.ldx[0]=K;it.x[0]=a.x+Pad;
    it.q[0]=a.q+Pad;it.d[0]=a.d+Pad;it.s[0]=a.sums+Pad;
    blockIdx.z=0;
    for(blockIdx.y=0;blockIdx.y<T;blockIdx.y++)
        strata_ds4_launch(q8_quant_multi_kernel,K/256,256,0,nullptr,it);
}
bool dispatch_case(Data& a,int T,int id,int guard){
    struct {bool gguf=true;}pk;
    struct {int q_lora=1280;bool glm5=false;}g;
    struct {bool mtp=false;x3::Mat wq_b;}l;
    float y[1];
    struct {int id;float *qr,*q;}d{id,a.x+Pad,y};
    bool dump_s=guard==1;
    int nm=guard==2?2:1,D=5120,H=4,NHL=64,HD=512,HQ=NHL*HD;
    if(guard==3)l.wq_b.K=14;
    if(guard==4)l.wq_b.n--;
    if(guard==5)pk.gguf=false;
    if(guard==6)l.mtp=true;
    if(guard==7)g.glm5=true;
    if(guard==8)sc.ms=nullptr;
    auto job=[](const x3::Mat& m,float* x,float* y,int t,int k,int n){
        return x3::MvJob{&m,x,y,t,(size_t)k,(size_t)n};
    };
    auto mv=[](auto&,std::initializer_list<x3::MvJob>,std::string&){++old_mv;return true;};
    auto finish=[](auto...){++old_finish;};
    std::string err;
    cudaStream_t s=nullptr;
    Finish fq;fq.w=a.w;fq.eps=1.e-6f;
    if(guard==9)fq.quant=1;
    @CALL@
    @TAIL@
    return true;
}
float reduce(float* v){
    for(int o=16;o;o>>=1)for(int j=0;j<o;++j)v[j]+=v[j+o];
    return v[0];
}
uint32_t witness(const Data& a,bool reverse){
    const float* x=a.x+Pad+K;
    float lane[256],warps[32]={};
    for(int i=0;i<256;++i){
        float s=0;
        for(int j=0;j<5;++j){
            float v=x[i+256*((reverse&&j<2)?1-j:j)];
            s=std::fma(v,v,s);
        }
        lane[i]=s;
    }
    for(int j=0;j<8;++j)warps[j]=reduce(lane+32*j);
    float arg=reduce(warps)/float(K)+1.e-6f;
    return __float_as_uint(x[0]*float(1./std::sqrt(double(arg)))*a.w[0]);
}
int main(){
    bool enabled=!strcmp(getenv("DS4_MI50_QOPT17"),"1") && !getenv("DS4_QUANT_SINGLE");
    assert(qopt17_enabled(0)==enabled);
    for(int id:{1,2,3,4,-1})assert(!qopt17_enabled(id));
    Data in,ref,out;
    auto check=[&](int t,int id,int guard){
        out=in;sc={out.q+Pad,out.d+Pad,out.sums+Pad};
        launches=gems=failed=old_mv=old_finish=0;
        bool ok=dispatch_case(out,t,id,guard);
        if(!enabled || t>2 || guard || id){
            assert(ok && !gems && !launches && old_mv==1 && old_finish==1);
            assert(!memcmp(&in,&out,sizeof(in)));return;
        }
        assert(ok==gemm_ok && gems==1 && launches==1 && !old_mv && !old_finish && failed==!gemm_ok);
        ref=in;reference(ref,t);
        assert(!memcmp(&ref,&out,sizeof(ref)));
    };
    // GPU0 qopt17: seed 1214, T=2, pattern=0, rep=19, row=1, col=0.
    std::mt19937 rng(1214);
    auto val=[&](){return float(int(rng()%65537)-32768)/8192.f;};
    memset(&in,0xa5,sizeof(in));
    for(auto& v:in.w)v=val();
    for(int rep=0;rep<=19;++rep)for(int i=0;i<2*K;++i)in.x[Pad+i]=val();
    uint32_t first=witness(in,false),swapped=witness(in,true);
    printf("ordered=%08x swapped=%08x\n",first,swapped);
    assert(first==0xbe9e3df5u && swapped==0xbe9e3df6u);
    check(2,0,0);
    if(enabled)assert(__float_as_uint(out.x[Pad+K])==first);
    check(1,0,0);
    for(int guard=1;guard<=9;++guard)check(1,0,guard);
    check(1,1,0);check(3,0,0);
    if(enabled){
        for(int i=0;i<2*K;++i)in.x[Pad+i]=i%2?-0.f:0.f;
        check(2,0,0);
        for(int i=0;i<2*K;++i)in.x[Pad+i]=i%31?val()*1.e-9f:1.e-5f;
        check(2,0,0);
        gemm_ok=false;check(1,0,0);
    }
}
"""


if __name__ == "__main__":
    unittest.main()
