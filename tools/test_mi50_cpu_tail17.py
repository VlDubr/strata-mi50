"""Run the MI50 single-expert decode scheduler with the real Pool and synthetic rows.

CXX=g++ python3 tools/test_mi50_cpu_tail17.py
CXX=clang++ python3 tools/test_mi50_cpu_tail17.py
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"
CXX = os.environ.get("CXX", "c++")
ENV = dict(DS4_MI50_CPU_TAIL17="1", DS4_POOL_BATCH_DONE="1", DS4_GG_IQ256="1",
           DS4_GG_Q8K_AVX2="1", DS4_XXS_ZEN2="1", DS4_QUANT_ROWS="16,17", DS4_Q3K_ZEN17="2")

CPP = r"""
#include "ds4_iq_pipeline.hpp"
#include "ds4_drain15.hpp"
#include "ds4_gguf_cpu.hpp"
#include <algorithm>
#include <cassert>
#include <cstring>

using namespace strata::ds4;
namespace gg = strata::ds4::gguf;
constexpr int E=5120, FF=2304, kWin=16, kEntMax=16, RB=64;
struct Layer { std::vector<int> ram{0,1}; };
struct Ent { int e=1, n=1, slot0=1, tok[2]={1,0}; };
struct Case {
    int lane_rows=2, nt=1, tg=16, td=11, gu=15, down=15, gate_rows=48;
    bool copy_mode=true, resident=true, store=false, cpulog=false, prof_on=false, ordered=false;
    std::string ram_stripe;
};
bool split;
int width;
std::atomic<int> gates, downs, quants;
const uint8_t weights[6]{};

namespace strata::ds4::gguf {
void iq_cpu_gate_up(const IqCpu&, const uint8_t* g, const uint8_t* u, const void* const* a,
                    int nt, float* const* h, int lo, int hi, float limit) {
    assert(g==weights+3 && u==weights+4 && limit==10.f);
    assert(lo>=0 && hi<=FF && hi-lo==(split && lo>=1536 ? 24 : width));
    assert(!quants && !downs);
    for (int i=0; i<nt; ++i)
        for (int k=lo; k<hi; ++k)
            h[i][k] = *(const float*)a[i] + k;
    ++gates;
}
void iq_cpu_quant(int type, const float* h, int n, void* dst) {
    assert(gates==(split ? 64 : FF/width) && !downs && n==FF && type>=0);
    for (int k=0; k<n; ++k) assert(h[k]==h[0]+k);
    std::memcpy(dst,h,n*sizeof(float));
    ++quants;
}
void iq_cpu_down(const IqCpu&, const uint8_t* w, const void* const* h, int nt, float* const* y,
                 int lo, int hi) {
    assert(w==weights+5 && quants==nt);
    assert(lo>=0 && hi<=E && hi-lo==(split && lo>=4096 ? 32 : 64));
    for (int i=0; i<nt; ++i)
        for (int k=lo; k<hi; ++k)
            std::memcpy(y[i]+k, (const uint8_t*)h[i]+(k%FF)*4, 4);
    ++downs;
}
}

void check(Pool& pool, Case o, bool expected) {
    gates=downs=quants=0;
    split=expected;
    width=o.gate_rows;
    Layer l;
    if (!o.resident) l.ram[1]=-1;
    const int ne=1, lane_rows=o.lane_rows, gate_rows=width, GB=FF/width;
    constexpr int NH=1, FFh=FF, Eh=E, DB=E/RB;
    const bool prof_on=o.prof_on, cpulog=o.cpulog, copy_mode=o.copy_mode, store=o.store;
    const float lim=10.f;
    int index=0;
    const int* ord=o.ordered ? &index : nullptr;
    Pool* pools[]={&pool};
    gg::IqCpu fm{o.tg,o.td,E,FF,o.gu,o.down};
    Ent ents[1];
    ents[0].n=o.nt;
    if (lane_rows==1) ents[0].tok[0]=0;
    float input[]={1.f, -20000.f};
    auto x_act=[&](const Ent& en,int i){return input+en.tok[i];};
    auto mx_part_ptr=[](const Layer&,int e,int r,int x){assert(x==0);return weights+3*e+r;};
    auto spread=[](int j,int){return j;};
    auto now_ms=[](){return 0.;};
    std::vector<float> c_xhd(4*FF, -999.f), c_yd(4*E, -999.f);
    std::vector<uint8_t> data((kWin+4)*E*4, 0xab);
    auto* aq=data.data();
    int calls=0;
    auto run_nodes=[&](int n,const std::function<void(int)>* f){++calls;pool.run(n,f[0]);};
    auto execute=[&]{
        double tq1=0, t_r1=0, t_q2=0;
        @ENGINE@
    };
    execute();
    assert(calls==(split ? 0 : 2) && downs==(split ? 96 : 80) && quants==o.nt);
    for (int i=0; i<4; ++i) {
        const bool active=i>=1 && i<=o.nt;
        for (int k=0; k<E; ++k)
            assert(c_yd[i*E+k]==(active ? input[ents[0].tok[i-1]]+k%FF : -999.f));
        if (!active) for (int k=0; k<FF; ++k) assert(c_xhd[i*FF+k]==-999.f);
    }
    for (int i=0; i<(kWin+1)*E*4; ++i) assert(aq[i]==0xab);
}

int main(int argc,char** argv) {
    assert(argc==2);
    const bool enabled=std::atoi(argv[1]);
    Pool pool(15);
    for (int tg : {16,17,22}) {
        Case c;
        c.tg=tg;
        c.lane_rows=1; check(pool,c,enabled);
        c.lane_rows=2; check(pool,c,enabled);  // only the second token hit this expert
        c.nt=2; check(pool,c,enabled);
    }
    if (!enabled) return 0;
    auto reject=[&](Case c){check(pool,c,false);};
    Case c;
    c.lane_rows=0; reject(c);
    c.lane_rows=3; reject(c);
    c.lane_rows=1; c.nt=2; reject(c);
    c=Case{}; c.tg=18; reject(c);
    c=Case{}; c.td=12; reject(c);
    c=Case{}; c.gu=14; reject(c);
    c=Case{}; c.down=14; reject(c);
    c=Case{}; c.resident=false; reject(c);
    c=Case{}; c.copy_mode=false; reject(c);
    c=Case{}; c.store=true; reject(c);
    c=Case{}; c.ordered=true; reject(c);
    c=Case{}; c.prof_on=true; reject(c);
    c=Case{}; c.cpulog=true; reject(c);
    c=Case{}; c.ram_stripe="32"; reject(c);
    c=Case{}; c.gate_rows=32; reject(c);
    c.gate_rows=64; reject(c);
    Pool smaller(7);
    check(smaller,Case{},false);
}
"""


class CpuTail(unittest.TestCase):
    @unittest.skipUnless(shutil.which(CXX), "requires C++17")
    def test_tail_and_fallbacks(self):
        src = (SRC / "ds4_model.cu").read_text(encoding="utf-8")
        self.assertIn("cpu_experts(l, &r.x[0][0], ents, (size_t) kMaxDim, po, T);", src)
        self.assertIn("return cpu_experts_mx(l, x, ents, ldx, ord, lane_rows);", src)
        self.assertIn("return cpu_experts_iq(l, x, ents, ldx, ord, lane_rows);", src)
        start = src.index("auto gate_band =", src.index("void cpu_experts_iq("))
        end = src.index("if (cpulog) t_r2", start)
        with tempfile.TemporaryDirectory() as d:
            cpp = Path(d) / "tail.cpp"
            exe = Path(d) / "tail"
            cpp.write_text(CPP.replace("@ENGINE@", src[start:end]), encoding="utf-8")
            subprocess.run([CXX, "-std=c++17", "-O2", "-pthread", "-I", str(SRC), "-DSTRATA_USE_HIP",
                            "-DSTRATA_EXPERIMENTAL_GFX906", "-fsanitize=undefined",
                            "-fno-sanitize-recover=all", str(cpp), "-o", str(exe)], check=True)
            base = dict(os.environ, **ENV)
            base.pop("DS4_Q3_ZEN2", None)
            for key, value in [(None, None), ("DS4_MI50_CPU_TAIL17", None),
                               ("DS4_MI50_CPU_TAIL17", "01"), ("DS4_Q3_ZEN2", "1"),
                               *((name, "0") for name in ENV)]:
                env = base.copy()
                if key:
                    if value is None:
                        del env[key]
                    else:
                        env[key] = value
                with self.subTest(key=key, value=value):
                    subprocess.run([str(exe), "0" if key else "1"], env=env, timeout=30, check=True)


if __name__ == "__main__":
    unittest.main()
