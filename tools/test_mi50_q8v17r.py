#!/usr/bin/env python3
"""CPU replay of Q8V17R packing and row expansion, plus dispatch checks.

CXX=clang++ UBSAN=1 python3 -B tools/test_mi50_q8v17r.py
GPU arithmetic and timings still require the HIP probes.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from . import mi50_gemv12_check, mi50_q8_proj, test_mi50_gpu11
else:
    import mi50_gemv12_check
    import mi50_q8_proj
    import test_mi50_gpu11

TOOLS = Path(mi50_q8_proj.__file__).resolve().parent
ENGINE = TOOLS.parent / "engine"


def harness(src):
    folder = ENGINE / "src/dsv41_mi50"
    cu = (folder / "ds4_gguf.cu").read_text(encoding="utf-8")
    num = (folder / "ds4_numerics.cuh").read_text(encoding="utf-8")
    sim = test_mi50_gpu11.PRELUDE.split("static int epoch;")[0]
    sim = sim[:sim.index("template<class A>")] + sim[sim.index("struct uint2"):]
    return "\n".join((
        sim, mi50_gemv12_check.PRELUDE.split("struct int2")[0], HOST,
        src[src.index("namespace x3 {"):src.index("void check(hipError_t err)")],
        num[num.index("namespace strata::ds4 {"):num.index("/// An E4M3")], "}",
        cu[cu.index("__global__ void q8_rows_kernel"):cu.index("__global__ void bf16_rows_kernel")],
        cu[cu.index("namespace mi50_q8v17r {"):cu.index("}  // namespace mi50_q8v17r")], "}",
        TEST,
    ))


HOST = r"""
#include <bit>
using std::min;
void __syncwarp() { std::abort(); }
float __shfl_xor_sync(unsigned,float,int) { std::abort(); }
uint32_t __funnelshift_r(uint32_t a,uint32_t b,unsigned s) { return ((uint64_t(b)<<32)|a)>>s; }
uint32_t __float_as_uint(float f) { return std::bit_cast<uint32_t>(f); }
uint16_t __half_as_ushort(_Float16 h) { return std::bit_cast<uint16_t>(h); }
_Float16 __float2half_rn(float f) { return (_Float16) f; }
Index gridDim;
unsigned mask;
template<class A, class... B>
void strata_ds4_launch(void (*fn)(A,B...), dim3 grid, int nt, int sh, cudaStream_t s,
                       const A&, B... extra) {
    assert(!s && !sh && !selected && nt > 0);
    selected = reinterpret_cast<Kernel>(fn);
    gridDim = {grid.x,grid.y};
    mask = (0u | ... | extra);
}
void strata_ds4_launch(void (*fn)(const uint8_t*,uint16_t*,bool,int), dim3 grid, int nt,
                       int sh, cudaStream_t s, const uint8_t* w,uint16_t* out,bool bf,int nv) {
    assert(!s && !sh && nt == 256 && grid.y == 1 && grid.x == (nv+255)/256);
    for (blockIdx.x=0; blockIdx.x<grid.x; ++blockIdx.x)
        for (threadIdx.x=0; threadIdx.x<nt; ++threadIdx.x) fn(w,out,bf,nv);
}
"""


TEST = r"""
namespace r = mi50_q8v17r;
static_assert(r::K==5120 && r::L==5440 && r::TILE==1088);

void check_rows(int n) {
    const int k=5120, ld=5440, bytes=n*ld;
    std::mt19937 rng(17017+n);
    std::vector<uint8_t> raw(bytes);
    for (auto& b:raw) b=rng();
    for (int i=0; i<bytes; i+=34) raw[i+1] &= 0xbf; // finite scales, both signs
    std::vector<uint8_t> buf(bytes+32,0xad);
    auto* w=buf.data()+16;
    std::memcpy(w,raw.data(),bytes);
    assert(!r::pack(nullptr,bytes,n,k,ld));
    for (int bad:{-1,0,1,511,n-1}) assert(!r::pack(w,size_t(bad)*ld,bad,k,ld));
    for (int d:{-1,1}) {
        assert(!r::pack(w,bytes+d,n,k,ld));
        assert(!r::pack(w,bytes,n,k+d,ld));
        assert(!r::pack(w,bytes,n,k,ld+d));
    }
    assert(!std::memcmp(w,raw.data(),bytes));
    // Byte-wise host packing also works at an odd address. Only the
    // device readers below require 16-byte alignment.
    std::vector<uint8_t> odd(bytes+2,0xcd);
    std::memcpy(odd.data()+1,raw.data(),bytes);
    assert(r::pack(odd.data()+1,bytes,n,k,ld));
    assert(r::pack(w,bytes,n,k,ld));
    assert(odd.front()==0xcd && odd.back()==0xcd && !std::memcmp(odd.data()+1,w,bytes));
    for (int i=0;i<16;++i) assert(buf[i]==0xad && w[bytes+i]==0xad);
    // Invert the layout independently, comparing every original Q8_0 byte.
    for (int row=0; row<n; ++row) for (int b=0;b<160;++b) {
        const auto* t=w+row*ld+(b/32)*1088;
        const auto* orig=raw.data()+row*ld+b*34;
        for (int j=0;j<34;++j) {
            int p=j<2 ? (b%32)*2+j : 64+((j-2)/16)*512+(b%32)*16+(j-2)%16;
            assert(orig[j]==t[p]);
        }
    }
    std::vector<uint16_t> ref(n*k+16,0xbeef), got(ref);
    auto* dst=got.data()+8;
    for (int bad:{-1,0,1281}) assert(!r::rows(w,bad,k,ld,dst,false,nullptr));
    assert(!r::rows(nullptr,n,k,ld,dst,false,nullptr));
    assert(!r::rows(w,n,k,ld,nullptr,false,nullptr));
    assert(!r::rows(w+1,n,k,ld,dst,false,nullptr));
    assert(!r::rows(w,n,k,ld,dst+1,false,nullptr));
    assert(!r::rows(w,n,k-32,ld,dst,false,nullptr));
    assert(!r::rows(w,n,k,ld+16,dst,false,nullptr));
    assert(got==ref);
    for (bool bf:{false,true}) for (int count:{1,511,n}) {
        const int start=n-count;
        std::fill(got.begin(),got.end(),0xbeef);
        ref=got;
        blockIdx=threadIdx={}; gridDim=blockDim={1,1};
        q8_rows_kernel(raw.data()+start*ld,ld,k,count,ref.data()+8,bf);
        assert(r::rows(w+start*ld,count,k,ld,dst,bf,nullptr));
        assert(ref==got);
    }
}

template<int NC> void dispatch() {
    alignas(16) int8_t a[32]{};
    float x{};
    BfJobs jobs{};
    for (int j=0;j<4;++j) {
        auto& v=jobs.j[j];
        v.w=v.xq=a; v.y=&x; v.xd=&x;
        v.n=j?512:1280; v.k=5120; v.ld=5440; v.ncol=j?1:NC;
    }
    for (int n:{1,2,3,4}) for (unsigned m:{1u,2u,3u}) {
        if (m >= (1u<<n)) continue;
        selected=nullptr;
        mv_launch<NC>(2,jobs,n,1280,true,nullptr,m);
        const bool fast=m==3;
        assert(selected && gridDim.y==(fast?1:n));
        if (!fast) assert(mask==m && selected==reinterpret_cast<Kernel>(r::vector17r_generic<NC>));
        else {
            const int per = (NC==16 || (NC==1 && n==3) || (NC==8 && n>2)) ? 8 : 4;
            assert(mask==0 && gridDim.x*per==1280+(n-1)*512);
            assert(selected!=reinterpret_cast<Kernel>(q8_mv_kernel<NC,true>));
        }
    }
    auto& z=jobs.j[1];
    z.w=a+1; assert(!r::eligible(jobs,2,1280,3,NC));
    z.w=a; z.xq=a+1; assert(!r::eligible(jobs,2,1280,3,NC));
    z.xq=a; z.ncol=NC+1; assert(!r::eligible(jobs,2,1280,3,NC));
    z.ncol=1; z.ld++; assert(!r::eligible(jobs,2,1280,3,NC));
}
int main(int argc,char**) {
    for (int d:{0,1,2,3,4,5,-1,0}) {
        device=d;
        assert(r::enabled()==(argc==1 && (d==0 || d==2)));
    }
    if (argc>1) return 0;
    check_rows(512); check_rows(1280);
    dispatch<1>(); dispatch<2>(); dispatch<4>(); dispatch<8>(); dispatch<16>();
}
"""


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which(os.getenv("CXX", "c++")),
                     "requires a Linux C++20 compiler")
class Q8V17R(unittest.TestCase):
    def test_selected(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "probe.cu"
            exe = Path(tmp) / "host"
            subprocess.run([sys.executable, "-B", TOOLS / "mi50_q8_proj.py", "--selected", "--emit", src],
                           check=True)
            selected = src.read_text(encoding="utf-8")
            self.assertEqual(selected, mi50_q8_proj.source(ENGINE, selected=True))
            self.assertIn('{"selected", submit<NC, kThreads, -2, 1>', selected)
            flags = ["-fsanitize=undefined", "-fno-sanitize-recover=all"] if os.getenv("UBSAN") else []
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O1", "-fno-strict-aliasing",
                            *flags, "-I", ENGINE / "include", "-x", "c++", "-", "-o", exe],
                           input=harness(selected), text=True, check=True)
            for flag in (None, "0", "11", "1"):
                env = os.environ.copy()
                env.pop("DS4_MI50_Q8V17R", None)
                if flag is not None:
                    env["DS4_MI50_Q8V17R"] = flag
                subprocess.run([exe] if flag == "1" else [exe, "off"], env=env, check=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
