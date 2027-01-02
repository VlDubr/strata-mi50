"""Replay all three full-window ATT17 production kernels with cooperative CPU lanes.

Linux or WSL: CXX=clang++ UBSAN=1 python3 -B tools/test_mi50_att17_next.py
The HIP --planes benchmark in mi50_att17.py checks the real GPU instructions.
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mi50_att17 as bench
from test_mi50_publish import CPU


MOCK = r"""
#include <algorithm>
#include <random>
#include <type_traits>
#define __align__(n)
#define __host__
#define __gfx906__ 1
#define __fmaf_rn std::fma
using std::min;
constexpr int kThreads = 256;
struct alignas(16) uint4 { uint32_t x,y,z,w; };
uint4 make_uint4(uint32_t x,uint32_t y,uint32_t z,uint32_t w) { return {x,y,z,w}; }
uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u,&f,4); return u; }
float __uint_as_float(uint32_t u) { float f; std::memcpy(&f,&u,4); return f; }
_Float16 __ushort_as_half(uint16_t u) { _Float16 f; std::memcpy(&f,&u,2); return f; }
float __half2float(_Float16 f) { return f; }
int __float_as_int(float f) { int i; std::memcpy(&i,&f,4); return i; }
float __int_as_float(int i) { float f; std::memcpy(&f,&i,4); return f; }
int swizzle(int v, int ctrl) {
    assert((ctrl & 1023) == 31);
    return __shfl_xor_sync(0xffffffffu, v, ctrl >> 10);
}
int dpp(int v, int ctrl, int row, int bank, bool bound) {
    assert(row==15 && bank==15 && !bound);
    const int lane = threadIdx.x;
    int from;
    if (ctrl < 256)
        from = (lane & ~3) | ((ctrl >> (2*(lane&3))) & 3);
    else {
        assert(ctrl == 0x128 || ctrl == 0x12c);
        from = (lane & ~15) | ((lane+16-(ctrl & 15)) & 15);
    }
    static int words[kMaxThreads];
    words[lane] = v;
    yield_warp();
    const int out = words[from];
    yield_warp();
    return out;
}
#define __builtin_amdgcn_mov_dpp dpp
#define __builtin_amdgcn_ds_swizzle swizzle
"""

REPLAY = r"""
constexpr int heads=64, dim=512, pad=64, words=heads*dim;
static float q[words], sink[heads], ref[words+2*pad], got[words+2*pad];
alignas(16) static uint16_t win[128*dim], kv[512*dim];
alignas(16) static uint8_t packed[512*288];
constexpr int span = 512*dim;
alignas(16) static uint16_t scratch[pad+kWin*span+pad];
static int ids[kWin*512];
int main() {
    std::mt19937 rng(1214);
    auto next = [&] {return (int(rng()%4096)-2048)*0.0009765625f;};
    auto bf = [&] {return uint16_t(uint32_t(__float_as_int(next()))>>16);};
    for (auto& f:q) f=next();
    for (auto& f:sink) f=next();
    for (auto& b:win) b=bf();
    for (auto& b:kv) b=bf();
    AttnRows ar{};
    std::memset(ref,0xa5,sizeof ref);
    std::memset(got,0xa5,sizeof got);
    std::memset(ref+pad,0xff,4*dim*sizeof(float));
    std::memset(got+pad,0xff,4*dim*sizeof(float));
    strata_ds4_launch(mi50_att17::prompt<2,4,256,2,4>,1,256,0,nullptr,
                      q,win,kv,512,ar,sink,.04419417382415922f,ref+pad);
    strata_ds4_launch(mi50_att17::prompt<2,4,256,2,8,true>,1,256,0,nullptr,
                      q,win,kv,512,ar,sink,.04419417382415922f,got+pad);
    for (int i=0; i<words+2*pad; ++i) {
        const bool active = i>=pad && i<pad+4*dim;
        if (std::memcmp(&ref[i],&got[i],4) ||
            (active ? !std::isfinite(got[i]) : uint32_t(__float_as_int(got[i]))!=0xa5a5a5a5u)) {
            std::fprintf(stderr,"i=%d ref=%a got=%a\n",i,ref[i],got[i]);
            return 1;
        }
    }
    // Exercise the real two unpackers, including the last query in a slab.
    for (int i=0; i<512*288; ++i) packed[i] = i%288<256 ? rng()%256 : 1+rng()%3;
    for (int i=0; i<kWin*512; ++i) ids[i] = (137*i+17*(i/512))%512;
    for (int y : {0, 1, 14, 15}) {
        std::memset(scratch,0xa5,sizeof scratch);
        ar.nsel[0] = 512;
        blockIdx.y = 0;
        strata_ds4_launch(unpack_sel_kernel,32,256,0,nullptr,packed,ids+y*512,512,ar,512,kv);
        blockIdx.y = y;
        strata_ds4_launch(mi50_att17::unpack_planes,32,256,0,nullptr,packed,ids,scratch+pad);
        auto* planes = scratch+pad+y*span;
        for (auto* p = scratch; p < planes; ++p) assert(*p == 0xa5a5);
        for (auto* p = planes+span; p < scratch+pad+kWin*span+pad; ++p) assert(*p == 0xa5a5);
        for (int row=0; row<512; ++row)
            for (int i=0; i<512; ++i) {
                const int col = (i/8%2)*256+(i/16)*8+i%8;
                assert(kv[row*512+i] == planes[row*512+col]);
            }
    }
    blockIdx.y = 0;
    for (auto& f:q) f *= .02f;
    std::memset(ref+pad,0xff,4*dim*sizeof(float));
    std::memset(got+pad,0xff,4*dim*sizeof(float));
    strata_ds4_launch(mi50_att17::prompt<2,4,256,2,4>,1,256,0,nullptr,
                      q,win,kv,512,ar,sink,.04419417382415922f,ref+pad);
    strata_ds4_launch(mi50_att17::prompt<2,4,256,2,16,true,true>,1,256,0,nullptr,
                      q,win,scratch+pad+15*span,512,ar,sink,.04419417382415922f,got+pad);
    assert(!std::memcmp(ref, got, sizeof got));
    for (int i=0; i<words+2*pad; ++i)
        assert(i>=pad && i<pad+4*dim ? std::isfinite(got[i]) : __float_as_uint(got[i])==0xa5a5a5a5u);
    std::puts("2048 exact words per variant, guards intact");
}
"""


def program():
    cpu = CPU.replace("struct Index { int x; }", "struct Index { int x, y; }")
    cpu = cpu.replace("threads == 1 ||", "threads == 256 ||").replace("phases < 4096", "phases < 30000")
    cpu = cpu.replace("blocks <= kWin", "blocks <= 32")
    kernels = bench.source(planes=True)
    att13 = (bench.SRC / "ds4_att13.inc").read_text(encoding="utf-8")
    att17 = (bench.SRC / "ds4_att17.cuh").read_text(encoding="utf-8").replace("#pragma once", "")
    return (cpu + MOCK + bench.part(kernels, "struct AttnScratch {", "constexpr int kAttTile =")
            + bench.part(kernels, "constexpr int kStage = 16;",
                         "template <int G>\n__global__ void __launch_bounds__(kThreads) sparse_attn_packed_kernel")
            + "namespace mi50_att13 {\n" + bench.function_body(att13, "__device__ __forceinline__ float sum(")
            + "}\n" + att17 + REPLAY)


class Attention17Next(unittest.TestCase):
    def test_replay(self):
        if not sys.platform.startswith("linux"):
            self.skipTest("cooperative lanes require Linux ucontext")
        flags = ["-std=c++17", "-O2"]
        if os.environ.get("UBSAN") == "1":
            flags.extend(["-fsanitize=undefined", "-fno-sanitize-recover=all"])
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "att17"
            subprocess.run([os.environ.get("CXX", "c++"), *flags, "-x", "c++", "-", "-o", exe],
                           input=program(), text=True, check=True)
            subprocess.run([exe], check=True, timeout=60)

    def test_benchmark(self):
        code = bench.source(next_mode=True)
        self.assertIn("#define CHECK_NEXT 1", code)
        self.assertIn("#define LARGE_SLAB 1", code)
        self.assertIn("mi50_att17::prompt<2, G, NT, 2, 8, true>", code)
        self.assertIn("sparse_attn_packed_kernel<8>", code)
        self.assertIn("scratch overwrite", code)
        planes = bench.source(planes=True)
        self.assertIn("#define CHECK_PLANES 1", planes)
        self.assertIn("mi50_att17::prompt<2, G, NT, 2, 16, true, true>", planes)
        self.assertIn('{"att17_3", launch_prod<4>', planes)

    def test_production_dispatch(self):
        bench.run_host_test()


if __name__ == "__main__":
    unittest.main()
