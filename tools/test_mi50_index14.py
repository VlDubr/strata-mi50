#!/usr/bin/env python3
"""Exercise the gated index dispatch and candidate lists without a GPU."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

CXX = os.environ.get("CXX", "c++")
SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"


def harness():
    kernels = (SRC / "ds4_kernels.cu").read_text(encoding="utf-8")
    header = (SRC / "ds4_kernels.cuh").read_text(encoding="utf-8")
    model = (SRC / "ds4_model.cu").read_text(encoding="utf-8")

    def part(text, start, end):
        a = text.index(start)
        return text[a:text.index(end, a)] + "\n"

    single = part(model, "const bool all_keys = all_fit && !(l.uses_cand", ";")
    multi = part(model, "const bool all_keys = all_fit && !any_restrict", ";")
    return (HEAD + part(header, "struct Rows {", "/// The indexer's scores")
            + part(header, "struct KvPtrs {", "/// index_score over T conversations")
            + part(kernels, "void rows_at(", "// -----")
            + part(kernels, "#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)\n"
                    "bool mi50_index14_enabled()", "void topk(")
            + part(kernels, "static int mi50_long_span(", "template<int Span, int First, int Last,")
            + MOCK + part(model, "    int index_identity_limit(", "    static constexpr int kSlots")
            + "bool skip(const Layer& l, int clen_max, bool restrict_, bool multi) const {\n"
            + "bool all_fit = clen_max <= g.ix_topk, any_restrict = restrict_ && l.uses_cand;\n"
            + "if (multi) {\n" + multi + ";return all_keys;\n}\n"
            + single + "; return all_keys;}\n};\n" + TEST)


HEAD = r"""
#include <cassert>
#include <atomic>
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <string>
#define STRATA_USE_HIP 1
#define STRATA_EXPERIMENTAL_GFX906 1
constexpr int kWin = 16, kKvBf16 = 0, kKvFp4p = 3, kThreads = 256;
using std::min;
using cudaStream_t = void*;
struct dim3 { dim3(int, int) {} };
int cdiv(int x, int d) {return (x+d-1)/d;}
std::string last;
#define strata_ds4_launch(...) last = #__VA_ARGS__
bool supported = true;
bool mi50_wave64() {return supported;}
namespace mi50_index15 {
std::atomic<bool> rejected{false};
template<bool Multi, typename... A> bool verify(A...) {return false;}
}
"""


MOCK = r"""
void topk(const float*, long long, int T, Rows r, const int* cand, int, int, int* out, int stride, cudaStream_t) {
    assert(!cand);
    for (int t = 0; t < T; ++t) {
        int n, k;
        rows_at(r, t, n, k);
        assert(k >= n && stride >= n);
        for (int i = 0; i < n; ++i) out[t * stride + i] = i;
    }
}
struct Layer { bool cand_src, uses_cand; };
struct Model {
    struct { int ix_topk = 512, cand_topk = 2048, cand_blk = 8; } g;
    size_t bm_stride() const { return 32768; }
    size_t cand_stride() const { return std::max(g.cand_topk, 32); }
"""


TEST = r"""
constexpr int stride = 262144, cap = 32768, cs = 2048, os = 512;
void test_long(bool on) {
    std::vector<float> memory(2*stride + cap*4);
    float* base = memory.data()+cap;
    float* tmp = base+2*stride;
    int* cand = reinterpret_cast<int*>(tmp+cap);
    int* out = cand+2*cs;
    for (int T : {1,2}) {
        for (int n : {16383,16384,16385,32768,32769,65536,131072,131073,262144}) {
            Rows r{};
            r.n[T-1] = n;
            r.k[T-1] = 512;
            int span = n <= 32768 ? 4096 : n <= 131072 ? 8192 : 16384;
            int need = T*1024*cdiv(n,span);
            int want = on && n>=16384 ? span : 0;
            auto run = [&](float* scr, int count=cap, int input=stride, int output=os, int batch=-1) {
                return mi50_long_span(base,input,batch==-1?T:batch,r,nullptr,0,1,out,output,scr,count);
            };
            assert(run(tmp,need) == want);
            assert(!run(tmp,need-1) && !run(nullptr));
            assert(!run(tmp,cap,n-1) && !run(tmp,cap,stride,os-1));
            assert(!run(tmp,cap,stride,os,0) && !run(tmp,cap,stride,os,3));
            assert(!run(base) && !run(base+T*stride-1) && !run(base-need+1));
            assert(run(base-need) == want && run(base+T*stride) == want);
            assert(!run(reinterpret_cast<float*>(out)-need+1) && !run(reinterpret_cast<float*>(out)+T*os-1));
            assert(run(reinterpret_cast<float*>(out)-need) == want);
            for (int mode : {1,2,3,4}) {r.gen=mode;assert(!run(tmp));}
            r.gen=0;
            r.k[T-1]=513;assert(!run(tmp,cap,stride,1024));
            r.k[T-1]=0;assert(!run(tmp));
            r.k[T-1]=512;
            r.n[T-1]=stride+1;assert(!run(tmp,cap,stride+1));
        }
    }
    Rows r{};
    r.n[0]=16384;r.k[0]=512;r.n[1]=65536;r.k[1]=512;
    r.use_cand_mask=1;r.cand_mask=1;
    auto masked = [&](int width, int block, float* scr) {
        return mi50_long_span(base,stride,2,r,cand,width,block,out,os,scr,cap);
    };
    assert(masked(cs,8,tmp)==(on?8192:0));
    assert(!masked(cs-1,8,tmp) && !masked(cs,0,tmp));
    assert(!masked(cs,8,reinterpret_cast<float*>(cand)-1));
    r.cand_mask=2;assert(!masked(cs,8,tmp));
    std::swap(r.n[0],r.n[1]);assert(masked(cs,8,tmp)==(on?8192:0));
    r.use_cand_mask=0;assert(!masked(cs,8,tmp));
}

int main(int argc, char** argv) {
    Model model;
    assert(argc==4);
    const bool enabled = !std::strcmp(argv[1],"1");
    for (bool device : {false,true}) {
        supported = device;
        bool on = enabled && supported;
        const bool on15 = supported && !std::strcmp(argv[3],"1");
        test_long(device && !std::strcmp(argv[2],"1"));
        assert(mi50_index14_enabled() == on);
        assert(mi50_index15_enabled() == on15);
        mi50_index15::rejected.store(true);
        assert(!mi50_index15_enabled());
        mi50_index15::rejected.store(false);
        for (int format : {kKvBf16, kKvFp4p})
        for (int heads : {16,32})
        for (int T : {1,2,16})
        for (int n : {511,512,513,8192,16383,16384,16385,262144})
        for (bool multi : {false,true}) {
            if (multi) index_score_multi(nullptr,nullptr,{},heads,128,T,n,nullptr,0,1,{},nullptr,n,nullptr,format);
            else index_score(nullptr,nullptr,nullptr,heads,128,T,n,nullptr,0,1,{},nullptr,n,nullptr,format);
            bool use15 = on15 && n >= 16384 && format == kKvFp4p && heads == 32;
            bool use14 = !use15 && on && format == kKvFp4p && heads == 32;
            assert((last.find("mi50_index15::score_tile") != std::string::npos) == use15);
            assert((last.find("mi50_index14::score_tile") != std::string::npos) == use14);
            if (use14) assert(last.find(T*n <= 16384 ? "<64, 2," : "<128, 4,") != std::string::npos);
        }
        for (int capacity : {16, 2048}) {
            model.g.cand_topk = capacity;
            for (int n : {1, 127, 128, 129, 511, 512, 513, 16383, 16384, 16385}) {
                bool restrict_ = (n+7)/8 > capacity;
                for (bool multi : {false,true}) {
                    assert(model.skip({false,false}, n, restrict_, multi) == (n <= 512));
                    assert(model.skip({false,true}, n, restrict_, multi) == (n <= 512 && !restrict_));
                    assert(model.skip({true,false}, n, restrict_, multi) == (on && n <= 512 && !restrict_));
                }
                if (!on || n > std::min(512,capacity*8)) continue;
                for (int R : {1,2})
                for (bool generated : {false,true}) {
                    Rows lim{};
                    lim.gen = generated;
                    lim.R = R;
                    int T = generated ? std::min(n*R, 128) : 5;
                    lim.p0 = n*R - T;
                    int stride = model.cand_stride();
                    std::vector<int> out((T+2)*stride, -1);
                    for (int t = 0; t < 5; ++t) lim.n[t] = t == 1 ? n : t*7%n;
                    model.identity_candidates(lim,T,nullptr,out.data()+stride,nullptr);
                    for (int t = -1; t <= T; ++t) {
                        int expected = 0;
                        if (t >= 0 && t < T) expected = (7 + (generated ? int((lim.p0+t+1)/R) : lim.n[t]))/8;
                        for (int i = 0; i < stride; ++i)
                            assert(out[(t+1)*stride+i] == (i < expected ? i : -1));
                    }
                }
            }
        }
    }
}
"""


@unittest.skipUnless(shutil.which(CXX), "requires a C++17 compiler")
class Index14Test(unittest.TestCase):
    def test_dispatch_and_identity(self):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "dispatch"
            flags = ["-std=c++17", "-O1"]
            if os.environ.get("UBSAN") == "1":
                flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
            subprocess.run([CXX, *flags, "-x", "c++", "-", "-o", str(exe)], input=harness(), text=True, check=True)
            for mode in ("", "0", "1", "10"):
                for long_mode in ("", "0", "1", "10"):
                    for mode15 in ("", "0", "1", "10"):
                        with self.subTest(mode=mode, long_mode=long_mode, mode15=mode15):
                            env = dict(os.environ, DS4_MI50_INDEX14=mode, DS4_MI50_LONG_TOPK=long_mode,
                                       DS4_MI50_INDEX15=mode15)
                            subprocess.run([exe, mode, long_mode, mode15], check=True, env=env)


if __name__ == "__main__":
    unittest.main()
