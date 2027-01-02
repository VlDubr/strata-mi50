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
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "check"
            flags = ["-fsanitize=undefined", "-fno-sanitize-recover=all"] if os.getenv("UBSAN") == "1" else []
            subprocess.run([os.environ.get("CXX","c++"), *flags, "-std=c++17", "-O2", "-ffp-contract=off",
                            "-x", "c++", "-", "-o", str(exe)], input=src+MAIN.replace("@PLAN@",plan), text=True, check=True, timeout=60)
            for value in ("", "2", "1"):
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
QuantItems items(Scratch* sc, float* x, int rep) {
    QuantItems it{};
    it.n=8;
    for(int i=0;i<8;i++){
        it.k[i]=4096; it.rows[i]=1; it.ldx[i]=4096;
        it.x[i]=x+i*4096;
        const int at=Slot*i+rep*8192;
        it.q[i]=sc->q+Pad+at; it.d[i]=sc->d+Pad+at/32; it.s[i]=sc->sums+Pad+at/16;
    }
    return it;
}
namespace iq { constexpr int kQ5_K = 13; }
namespace x3 { constexpr int kMaxMvCols = 16; }
constexpr int kMaxQK = 32768;
struct Job {int type=iq::kQ5_K, n=1024;};
void finish(float* x, int n, int len, long long stride, const Finish& f, cudaStream_t s) {
    strata_ds4_launch(finish_kernel<false>, n, 256, 0, s, x, len, stride, f);
}
bool plan(QuantItems& QI, float* unfinished, const Finish* fo, bool wrong=false, int id=0) {
    Job IJ[8];
    if (wrong) IJ[7].type=0;
    int n=8, nij=8;
    cudaStream_t s=nullptr;
@PLAN@    return packed;
}
int main(){
    const bool enabled = !std::strcmp(std::getenv("DS4_MI50_WOA17"),"1") && !std::getenv("DS4_QUANT_SINGLE");
    for(int id:{1,2,3,4,-1})assert(!woa17_enabled(id));
    assert(woa17_enabled(0)==enabled);
    struct Data {Scratch sc;float x[Dim+2*Pad];};
    auto a=new Data; auto b=new Data;
    std::mt19937 rng(1214);
    float freq[64];for(float& v:freq)v=(rng()%101+1)*0.001f;
    Finish f;f.freqs=freq;f.inverse=f.quant=1;f.pos=131071;f.vpp=64;f.rd=64;
    for(int rd:{32,64,128}) for(int pos:{0,131071,262143}) {
        f.rd=rd; f.pos=pos;
        std::memset(a,0xa5,sizeof(Data));
        const float samples[]={0.f,-0.f,1e-4f,-1e-4f,1e-7f,-1e-7f,1024.f,-1024.f,448.f,-448.f};
        for(int i=0;i<Dim;++i)
            a->x[i+Pad]=i<512?samples[i/64]:i%3?float(int(rng()%2049)-1024)/512.f:-0.f;
        *b=*a;
        auto q=items(&a->sc,a->x+Pad,0);
        auto z=items(&b->sc,b->x+Pad,0);
        // Fail closed on a malformed deferred projection. No launch, no store.
        launches=0;
        assert(!plan(q,nullptr,&f));
        f.vpp=32;
        assert(!plan(q,a->x+Pad,&f));
        f.vpp=64;
        assert(launches==0 && !std::memcmp(a,b,sizeof(Data)));
        finish(a->x+Pad,64,512,512,f,nullptr);
        assert(launches==1);
        for(blockIdx.z=0;blockIdx.z<8;++blockIdx.z)
            strata_ds4_launch(q8_quant_multi_kernel,16,256,0,nullptr,q);
        launches=0;
        // The rejected plans must perform finish exactly once, then quant_flush.
        bool wrong = pos==0 && rd==32;
        const int id=pos==0 && rd==128 ? 1 : 0;
        bool packed=plan(z,b->x+Pad,&f,wrong,id);
        assert(packed==(enabled && !wrong && id==0) && launches==1);
        if (!packed)
            for(blockIdx.z=0;blockIdx.z<8;++blockIdx.z)
                strata_ds4_launch(q8_quant_multi_kernel,16,256,0,nullptr,z);
        assert(!std::memcmp(a,b,sizeof(Data)));
        f.rd=16;
        launches=0;
        assert(!woa17(b->x+Pad,f,z.q[0],z.d[0],z.s[0],nullptr));
        assert(launches==0);
    }
    delete a;delete b;
}
"""


if __name__ == "__main__":
    unittest.main()
