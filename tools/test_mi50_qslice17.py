"""Replay the MI50 qslice17 production kernel and opt-in guards with CPU lanes."""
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
        src += MOCK + (SRC / "ds4_qslice17.inc").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "check"
            subprocess.run([os.environ.get("CXX","c++"), "-std=c++17", "-O2", "-ffp-contract=off",
                            "-x", "c++", "-", "-o", str(exe)], input=src+MAIN, text=True, check=True, timeout=60)
            for value in ("", "2", "1"):
                env = dict(os.environ, DS4_MI50_QSLICE17=value)
                subprocess.run([exe], env=env, check=True, timeout=45)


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
int main(){
    if (std::strcmp(std::getenv("DS4_MI50_QSLICE17"),"1")) {
        assert(!qslice17_enabled(0));return 0;
    }
    for(int id:{1,2,3,4,-1})assert(!qslice17_enabled(id));
    assert(qslice17_enabled(0));
    std::mt19937 rng(1214);
    float freq[64];for(float& v:freq)v=(rng()%101+1)*0.001f;
    for(int rd:{32,64,128}){
        std::vector<float> a(2*32768+64);
        for(float& v:a)v=float(int(rng()%2049)-1024)/512.f;
        auto b=a;
        Finish f;f.freqs=freq;f.pos=131071;f.vpp=64;f.rd=rd;
        launches=0;
        assert(!qslice17(0,b.data()+32,769,f,nullptr));
        f.quant=1;assert(!qslice17(0,b.data()+32,2,f,nullptr));f.quant=0;
        f.pos=INT32_MAX;assert(!qslice17(0,b.data()+32,2,f,nullptr));f.pos=131071;
        assert(!launches);
        strata_ds4_launch(finish_kernel<false>,128,256,0,nullptr,a.data()+32,512,512LL,f);
        assert(qslice17(0,b.data()+32,2,f,nullptr));
        assert(launches==2 && !std::memcmp(a.data(),b.data(),a.size()*4));
    }
}
"""


if __name__ == "__main__":
    unittest.main()
