"""Shared Q5_K w2 on the async decode path, including real HIP launch guards."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import mi50_qkring17 as replay
from mi50_att17 import SRC, part, function_body
from test_mi50_publish import CPU
from test_mi50_woa17 import MOCK


def source():
    sim = CPU.replace("struct Index { int x; }", "struct Index { int x, y, z; }")
    sim = sim.replace("threads == 1 || threads == 512 || threads == 1024", "threads==256")
    sim = sim.replace("blocks <= kWin", "blocks <= 512")
    cu = (SRC / "ds4_kernels.cu").read_text(encoding="utf-8")
    gg = (SRC / "ds4_gguf.cu").read_text(encoding="utf-8")
    model = (SRC / "ds4_model.cu").read_text(encoding="utf-8")
    src = replay.INCLUDES + sim + MOCK
    src += "constexpr int kThreads=256,kWarps=8; namespace x3 {constexpr int kMaxMvJobs=8;}\n"
    src += part(cu, "template<int Offset, bool Fast>", "// a warp a token: lane j")
    src += function_body(cu, "__global__ void swiglu_kernel")
    src += part(gg, "constexpr int kQuantItems =", "int quant_add(")
    woa = (SRC / "ds4_woa17.inc").read_text(encoding="utf-8")
    src += part(woa, "namespace woa17_detail {", "template<bool Pair>") + "}\n"
    src += (SRC / "ds4_swig17.inc").read_text(encoding="utf-8")
    src += STUB
    src += function_body(gg, "static void iq_job(")
    src += function_body(gg, "bool try_swig17(")
    layer = model[model.index("if (wp.async) {", model.index('dump_sub(d, "ffn_x", l.il, p0, T, d.x,')):]
    dispatch = part(layer, "            bool shared_ready17 = false;", "            prof_mark(d, 2);")
    return src + MAIN.replace("@CALL@", dispatch)


class Swig17(unittest.TestCase):
    def test_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "check"
            flags = ["-fsanitize=undefined", "-fno-sanitize-recover=all"] if os.getenv("UBSAN") == "1" else []
            subprocess.run([os.environ.get("CXX", "c++"), *flags, "-std=c++17", "-O2",
                            "-ffp-contract=off", "-x", "c++", "-", "-o", str(exe)],
                           input=source(), text=True, check=True, timeout=60)
            for value, single in (("",False), ("2",False), ("1",True), ("1",False)):
                env = dict(os.environ, DS4_MI50_SWIG17=value, DS4_MI50_WOA17="0")
                env.pop("DS4_QUANT_SINGLE", None)
                if single:
                    env["DS4_QUANT_SINGLE"] = "1"
                subprocess.run([exe], env=env, check=True, timeout=45)


STUB = r"""
#include <string>
namespace x3 {
struct Mat {int fmt=4,K=13,k=2304,n=5120; const void* raw=this;};
struct MvJob {
    const Mat* m;const float* xf;float* y;int ncol;size_t xf_cs,y_cs;
    const float* bias=nullptr;float alpha=1.f;
};
}
struct Scratch { int8_t* mq; float* md; int16_t* ms; };
Scratch sc;
Scratch* scratch(cudaStream_t){return &sc;}
size_t row_stride(const x3::Mat&){return 1584;}
constexpr int kFmtGG=4,kFmtWq17=5;
static bool gemm_ok=true;
static int gems,failed,old_mv,old_swig;
void fail(const char*){++failed;}
void check(const char*){}
namespace iq {
constexpr int kQ5_K=13,kPackedWq17=-17;
struct MvJob {
    const uint8_t* w;size_t ld;int type,k,n,ncol;
    const int8_t* xq;const float* xd;const int16_t* xs;
    float* y;size_t ycs;const float* bias;float alpha;
};
bool mv(const MvJob* b,int n,cudaStream_t){
    assert(n==1 && b->ld==1584 && b->type==13 && b->k==2304 && b->n==5120);
    assert(b->w && b->xq==sc.mq && b->xd==sc.md && b->xs==sc.ms && b->y);
    assert(b->ycs==5120 && !b->bias && b->alpha==1.f);
    ++gems;
    return gemm_ok;
}
}
namespace gg {
"""
MAIN = r"""
}

constexpr int K=2304,Pad=32,Rows=2,Cap=Rows*K;
struct Data {
    float g[Cap+2*Pad],u[Cap+2*Pad],h[Cap+2*Pad];
    int8_t q[Cap+2*Pad];
    float d[Cap/32+2*Pad];
    int16_t sums[Cap/16+2*Pad];
};
void fill(Data& a,int t,int pat,unsigned seed){
    memset(&a,0xa5,sizeof(a));
    std::mt19937 rng(seed);
    auto rnd=[&](){return float(int(rng()%65537)-32768)/4096.f;};
    for(int i=0;i<t*K;i++){
        float x=rnd(),y=rnd();
        if(pat==1){x=i&1?-0.f:0.f;y=i&2?-1.f:1.f;}
        if(pat==2){
            const float edge[]={0.f,-0.f,-1.e30f,-104.f,-89.f,-88.f,-8.f,8.f,80.f,104.f,1.e30f,0x1.fffffep127f};
            x=edge[(i+seed)%12];y=i&1?-0.5f:0.5f;
        }
        if(pat==3){
            x=std::nextafter((rng()&1)?8.f:-8.f,rnd());
            y=std::nextafter((rng()&1)?8.f:-8.f,rnd());
        }
        if(pat==4){
            // Constant gated multiplier. Perturb each up value on
            // either side of the nearest-even Q8 boundary.
            x=2.f;
            y=(i&31)==0?1.f:std::nextafter((float(int(rng()%254)-127)+0.5f)/127.f,rnd());
        }
        if(pat==5){x=rnd()*1.e-10f;y=rnd()*1.e-10f;}
        if(pat==6){x=std::ldexp(rnd(),int(rng()%31)-15);y=std::ldexp(rnd(),int(rng()%31)-15);}
        a.g[i+Pad]=x;a.u[i+Pad]=y;
    }
}
QuantItems quant(Data* a,Data* dest,int t){
    QuantItems it{};
    it.n=1;it.x[0]=a->h+Pad;it.ldx[0]=K;it.k[0]=K;it.rows[0]=t;
    it.q[0]=dest->q+Pad;it.d[0]=dest->d+Pad;it.s[0]=dest->sums+Pad;
    return it;
}

void reference(Data& a,int T,float lim){
    strata_ds4_launch(swiglu_kernel,T*9,256,0,nullptr,a.g+Pad,a.u+Pad,T*K,lim,a.h+Pad);
    auto it=quant(&a,&a,T);
    blockIdx.z=0;
    for(blockIdx.y=0;blockIdx.y<T;blockIdx.y++)
        strata_ds4_launch(q8_quant_multi_kernel,K/256,256,0,nullptr,it);
}
bool dispatch_case(Data& a,int T,float lim,int id,int guard){
    struct {bool gguf=true;}pk;
    struct {bool glm5;float lim;}g{false,lim};
    struct {bool mtp=false;x3::Mat s2;}l;
    float y[1];
    struct {int id;float *sg,*su,*sh,*sh_out;}d{id,a.g+Pad,a.u+Pad,a.h+Pad,y};
    bool dump_s=guard==1;
    int nm=guard==2?2:1,D=5120,H=4,FF=2304;
    if(guard==3)l.s2.K=14;
    if(guard==4)l.s2.n--;
    if(guard==5)pk.gguf=false;
    if(guard==6)l.mtp=true;
    if(guard==7)g.glm5=true;
    if(guard==8)sc.ms=nullptr;
    if(guard==9)d.sh=d.sg;
    if(guard==10)FF=2048;
    if(guard==11)l.s2.k=2048;
    if(guard==12)l.s2.fmt=0;
    auto job=[](const x3::Mat& m,float* x,float* y,int t,int k,int n){
        return x3::MvJob{&m,x,y,t,(size_t)k,(size_t)n};
    };
    auto mv=[](auto&,std::initializer_list<x3::MvJob>,std::string&){++old_mv;return true;};
    auto swiglu=[](auto...){++old_swig;};
    std::string err;
    cudaStream_t s=nullptr;
    @CALL@
    return true;
}
int main(){
    bool enabled=!strcmp(getenv("DS4_MI50_SWIG17"),"1") && !getenv("DS4_QUANT_SINGLE");
    assert(swig17_enabled(0)==enabled);
    for(int id:{1,2,3,4,-1})assert(!swig17_enabled(id));
    Data in,ref,out;
    auto exercise=[&](int t,int id,int guard,int pat,float lim){
        fill(in,2,pat,1214+pat);
        out=in;sc={out.q+Pad,out.d+Pad,out.sums+Pad};
        launches=gems=failed=old_mv=old_swig=0;
        bool ok=dispatch_case(out,t,lim,id,guard);
        if(!enabled || t>2 || guard || id){
            assert(ok && !gems && !launches && old_mv==1 && old_swig==1);
            assert(!memcmp(&in,&out,sizeof(in)));return;
        }
        assert(ok==gemm_ok && gems==1 && launches==1 && !old_mv && !old_swig && failed==!gemm_ok);
        ref=in;reference(ref,t,lim);
        assert(!memcmp(&ref,&out,sizeof(ref)));
    };
    for(int guard=0;guard<=12;++guard)exercise(1,0,guard,0,8.f);
    exercise(1,1,0,0,8.f);exercise(3,0,0,0,8.f);
    if(enabled){
        for(int p=0;p<7;++p)exercise(1+p%2,0,0,p,p%2?0.f:8.f);
        exercise(2,0,0,2,0.f);
        exercise(2,0,0,3,8.f);
        gemm_ok=false;exercise(1,0,0,0,8.f);
    }
}
"""


if __name__ == "__main__":
    unittest.main()
