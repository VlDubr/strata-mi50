"""Replay the MI50 woa17 production kernel and opt-in guards with CPU lanes."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import mi50_qkring17 as replay
from mi50_att17 import SRC, part
from test_mi50_publish import CPU


class Parity(unittest.TestCase):
    def test_exact(self):
        sim = CPU.replace("struct Index { int x; }", "struct Index { int x, y, z; }")
        sim = sim.replace("threads == 1 || threads == 512 || threads == 1024", "threads==256")
        sim = sim.replace("blocks <= kWin", "blocks <= 512")
        src = replay.INCLUDES + sim + replay.HOST + replay.common().split("namespace ring17 {")[0]
        src += MOCK + (SRC / "ds4_woa17.inc").read_text(encoding="utf-8")
        gg = (SRC / "ds4_gguf.cu").read_text(encoding="utf-8")
        src += "constexpr int kWarps=8; namespace x3 {constexpr int kMaxMvJobs=8;}\n"
        src += part(gg, "constexpr int kQuantItems =", "int quant_add(")
        plan = part(gg, "    bool packed = false;\n    if (fo)", "    if (!packed)\n#endif")
        model = (SRC / "ds4_model.cu").read_text(encoding="utf-8")
        defer = part(model, "        Finish* pending = nullptr;", "        // the batched path:")
        cancel = part(model, "        if (T == 2 && wp.nrow != 0 && !batch)", "        bool ring_ready =")
        multi = model[model.index("    bool attn_core_multi("):]
        copy = part(multi, "            Finish fo;", "            else finish(d.o,")
        main = MAIN.replace("@DEFER@", defer).replace("@CANCEL@", cancel).replace("@COPY@", copy)
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "check"
            flags = ["-fsanitize=undefined", "-fno-sanitize-recover=all"] if os.getenv("UBSAN") == "1" else []
            subprocess.run([os.environ.get("CXX","c++"), *flags, "-std=c++17", "-O2", "-ffp-contract=off",
                            "-x", "c++", "-", "-o", str(exe)], input=src+main.replace("@PLAN@",plan), text=True, check=True, timeout=60)
            for value in ("", "02", "1", "2"):
                env = dict(os.environ, DS4_MI50_WOA17=value)
                env.pop("DS4_QUANT_SINGLE", None)
                subprocess.run([exe], env=env, check=True, timeout=45)
            subprocess.run([exe], env=dict(env, DS4_QUANT_SINGLE=""), check=True, timeout=10)


MOCK = r"""
struct cudaDeviceProp { int warpSize; const char* gcnArchName; };
constexpr int cudaSuccess=0;
int cudaGetDeviceProperties(cudaDeviceProp* p,int id) {
    *p={id==3?32:64,id==1?"gfx9060":id==2?"gfx900":"gfx906:sramecc+"};
    return id==4?1:0;
}
int __float2int_rn(float f){return int(std::nearbyint(f));}
"""
MAIN = r"""
constexpr int Slot=16*32768, Pad=32, Dim=32768;
struct Scratch {
    int8_t q[8*Slot+2*Pad];
    float d[8*(Slot/32)+2*Pad];
    int16_t sums[8*(Slot/16)+2*Pad];
};
QuantItems items(Scratch* sc, float* x, int rep, int t) {
    QuantItems it{};
    it.n=8;
    for(int i=0;i<8;i++){
        it.k[i]=4096; it.rows[i]=t; it.ldx[i]=t==1?4096:32768;
        it.x[i]=x+i*4096;
        const int at=Slot*i+rep*16384;
        it.q[i]=sc->q+Pad+at; it.d[i]=sc->d+Pad+at/32; it.s[i]=sc->sums+Pad+at/16;
    }
    return it;
}
namespace iq { constexpr int kQ5_K = 13; }
namespace x3 { constexpr int kMaxMvCols = 16; }
constexpr int kMaxQK = 32768;
struct Job {int type=iq::kQ5_K, n=1024, k=4096, ncol=1; size_t ycs=8192,xf_cs=32768;};
void finish(float* x, int n, int len, long long stride, const Finish& f, cudaStream_t s) {
    strata_ds4_launch(finish_kernel<false>, n, 256, 0, s, x, len, stride, f);
}
bool plan(QuantItems QI, float* unfinished, const Finish* fo, int t, int id, int wrong) {
    Job IJ[8], jobs[8];
    for(auto& j:IJ) j.ncol=t;
    int n=8, nij=8;
    if(wrong==1) IJ[7].type=0;
    if(wrong==2) QI.ldx[6]++;
    if(wrong==3) QI.rows[1]++;
    if(wrong==4) QI.q[7]++;
    if(wrong==5) QI.d[6]++;
    if(wrong==6) QI.s[3]++;
    if(wrong==7) QI.x[1]++;
    if(wrong==8) jobs[2].xf_cs++;
    if(wrong==9) IJ[1].ycs++;
    if(wrong==10) nij=7;
    if(wrong==11) IJ[2].ncol++;
    if(wrong==12) QI.n=7;
    cudaStream_t s=nullptr;
@PLAN@    return packed;
}
namespace gg { constexpr int kFmtGG=4; }
bool defer(int T,int nrow,int64_t p0,int64_t second,bool mixed,bool batch,bool dump_s=false){
    struct {int nrow;int64_t rpos[2];}wp{nrow,{p0,second}};
    struct {bool gguf=true;}pk;
    struct {bool glm5=false;int o_lora=1024,rd=64;}g;
    struct L {bool mtp=false;struct M {int fmt=gg::kFmtGG;}wo_a[8];}l;
    if(mixed)l.wo_a[6].fmt=0;
    float x=1;const float* freqs=&x;
    struct {float* o;int id;}d{&x,0};
    int nm=1,D=5120,H=4,NHL=64,HD=512,OG=8;
    @DEFER@
    @CANCEL@
    if(!pending)return false;
    if(nrow==2){
        @COPY@
        assert(pending->freqs==freqs && pending->rd==64 && pending->vpp==64);
        assert(pending->inverse==1 && pending->quant==1 && pending->use_pos_row==1);
        assert(pending->pos_row[0]==p0 && pending->pos_row[1]==second);
    }
    return true;
}
int main(){
    const char* mode=std::getenv("DS4_MI50_WOA17");
    const int limit=std::getenv("DS4_QUANT_SINGLE")?0:!strcmp(mode,"2")?2:!strcmp(mode,"1")?1:0;
    for(int t:{1,2}) {
        for(int id:{1,2,3,4,-1})assert(!woa17_enabled(id,t));
        assert(woa17_enabled(0,t)==(t<=limit));
    }
    assert(!woa17_enabled(0,0)&&!woa17_enabled(0,3));
    assert(defer(1,1,7,0,false,false)==(limit>=1));
    assert(defer(2,0,INT32_MAX-1,0,false,false)==(limit==2));
    assert(defer(2,2,131071,47,false,true)==(limit==2));
    assert(!defer(2,0,INT32_MAX,0,false,false));
    assert(!defer(2,2,0,-1,false,true));
    assert(!defer(2,2,0,int64_t(INT32_MAX)+1,false,true));
    assert(!defer(2,2,0,47,true,true));
    assert(!defer(2,2,0,47,false,false));
    assert(!defer(2,2,0,47,false,true,true));
    assert(!defer(2,1,0,47,false,true));
    struct Data {Scratch sc;float x[2*Dim+2*Pad];};
    auto a=new Data; auto b=new Data;
    std::mt19937 rng(1214);
    float freq[64];for(float& v:freq)v=(rng()%101+1)*0.001f;
    Finish f;f.freqs=freq;f.inverse=f.quant=1;f.vpp=64;
    auto run_case=[&](int t,int rd,int pos,int second,int wrong,int id=0){
        f.rd=rd;f.pos=pos;f.use_pos_row=second>=0;f.pos_row[0]=pos;f.pos_row[1]=second;
        if(f.use_pos_row)f.pos=0;
        std::memset(a,0xa5,sizeof(Data));
        const float samples[]={0.f,-0.f,1e-4f,-1e-4f,1e-7f,-1e-7f,1024.f,-1024.f,448.f,-448.f};
        for(int i=0;i<t*Dim;++i)
            a->x[i+Pad]=i<640?samples[i/64]:i%3?float(int(rng()%2049)-1024)/512.f:-0.f;
        *b=*a;
        auto q=items(&a->sc,a->x+Pad,0,t);
        auto z=items(&b->sc,b->x+Pad,0,t);
        launches=0;
        assert(!plan(q,nullptr,&f,t,id,0));
        f.vpp=32;
        assert(!plan(q,a->x+Pad,&f,t,id,0));
        f.vpp=64;
        for(int bad=0;bad<9;++bad){
            Finish g=f;
            if(bad==0)g.rd=16;
            if(bad==1)g.inverse=0;
            if(bad==2)g.quant=0;
            if(bad==3)g.pos_step=2;
            if(bad==4){g.use_pos_row=1;g.pos_row[1]=-1;}
            if(bad==5){g.use_pos_row=0;g.pos=t==1?-1:INT32_MAX;}
            if(bad==6)g.use_pdst_row=1;
            if(bad==7)g.freqs=nullptr;
            if(bad==8)g.w=freq;
            assert(!woa17(b->x+Pad,t,g,z.q[0],z.d[0],z.s[0],nullptr));
        }
        assert(launches==0 && !std::memcmp(a,b,sizeof(Data)));
        finish(a->x+Pad,64*t,512,512,f,nullptr);
        assert(launches==1);
        auto flush=[&](QuantItems qi){
            for(blockIdx.y=0;blockIdx.y<t;++blockIdx.y)
                for(blockIdx.z=0;blockIdx.z<8;++blockIdx.z)
                    strata_ds4_launch(q8_quant_multi_kernel,16,256,0,nullptr,qi);
        };
        flush(q);
        launches=0;
        bool packed=plan(z,b->x+Pad,&f,t,id,wrong);
        assert(packed==(t<=limit && !wrong && id==0) && launches==1);
        if(!packed)flush(z);
        assert(!std::memcmp(a,b,sizeof(Data)));
    };
    if(limit==1){
        for(int rd:{32,64,128})for(int pos:{0,131071,262143})
            run_case(1,rd,pos,-1,pos==0&&rd==32,pos==0&&rd==128);
    }else run_case(1,64,131071,-1,0);
    run_case(2,64,131071,47,0);
    if(limit==2){
        for(int rd:{32,64,128}){
            run_case(1,rd,INT32_MAX,-1,0);
            run_case(2,rd,INT32_MAX-1,-1,0);
            run_case(2,rd,0,262143,0);
        }
        run_case(2,64,127,0,1);
        run_case(2,64,127,0,2);
        run_case(2,64,127,0,0,1);
    }
    delete a;delete b;
}
"""


if __name__ == "__main__":
    unittest.main()
