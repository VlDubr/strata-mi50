#!/usr/bin/env python3
"""Replay the MI50 prefill dispatcher with the actual gfx906 guard and mocked launch records."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

if __package__:
    from . import test_mi50_index14 as dispatch
else:
    import test_mi50_index14 as dispatch


STUB = r"""
constexpr int cudaSuccess = 0;
struct cudaDeviceProp { int warpSize; const char* gcnArchName; };
int device = 0;
int cudaGetDevice(int* d) { *d = device; return device == 6; }
int cudaGetDeviceProperties(cudaDeviceProp* p, int d) {
    *p = {d == 3 ? 32 : 64, d == 0 ? "gfx906" : d == 1 ? "gfx906:xnack-" :
          d == 2 ? "gfx9060" : d == 4 ? "gfx90a" : "gfx906"};
    return d == 5;
}
"""


TEST = r"""
#include <climits>
int main(int argc, char** argv) {
    assert(argc == 5);
    bool a = !std::strcmp(argv[1],"1"), b = !std::strcmp(argv[2],"1");
    bool c = !std::strcmp(argv[3],"1"), d = !std::strcmp(argv[4],"1");
    for (int gpu : {0,1,2,3,4,5,6,-1,0}) for (bool reject : {false,true}) {
        device = gpu;
        mi50_index15::rejected.store(reject);
        const bool ok = gpu == 0 || gpu == 1;
        const bool fast = b && ok && !reject;
        const bool eligible = fast && a && c && d;
        int idx = 0;
        auto check = [&](Rows r, int T, int n, bool want, bool multi=false, int heads=32,
                         int fmt=kKvFp4p, int blk=1, int cs=0, const int* cd=nullptr, int pitch=262208) {
            last.clear();
            if (multi) index_score_multi(nullptr,nullptr,KvPtrs{},heads,128,T,n,cd,cs,blk,r,nullptr,pitch,nullptr,fmt);
            else index_score(nullptr,nullptr,nullptr,heads,128,T,n,cd,cs,blk,r,nullptr,pitch,nullptr,fmt);
            const bool standard = fast && n >= 16384 && heads == 32 && fmt == kKvFp4p;
            const bool pair = (eligible && want) || (standard && c && !multi && T >= 4 && r.gen);
            assert((last.find("score_tile16") != std::string::npos) == pair);
            assert((last.find("cdiv(n, 512)") != std::string::npos) == pair);
            assert((last.find("mi50_index15::") != std::string::npos) == (standard || pair));
            assert((last.find("mi50_index14::") != std::string::npos) ==
                   (!standard && !pair && a && ok && heads == 32 && fmt == kKvFp4p));
        };
        Rows r{};
        r.gen=1; r.kcap=512; r.blk=8; r.ccap=2048;
        for (int R : {1,2}) for (int T : {1,2,3,4,6,7,8,9,10,31,32,33,64,256})
        for (int n : {511,512,513,527,528,544,1023,1024,1522,1523,1524,8192,16383,16384,16385})
        for (int odd=0; odd<R; ++odd) {
            r.R=R; r.p0=n*R-T+odd;
            const bool want=n>512 && n<16384 && (T==32 || ((T==7 || T==9) && n>=1523));
            check(r,T,n,want);
            check(r,T,n,false,true);
        }
        r.R=1; r.p0=1024;
        check(r,32,1056,true,false,32,kKvFp4p,1,0,nullptr,1056);
        check(r,32,1056,false,false,32,kKvFp4p,1,0,nullptr,1055);
        check(r,32,1056,false,false,31);
        check(r,32,1056,false,false,32,kKvBf16);
        check(r,32,1056,false,false,32,kKvFp4p,8);
        check(r,32,1056,false,false,32,kKvFp4p,1,2048);
        check(r,32,1056,false,false,32,kKvFp4p,1,0,&idx);
        for (long long p : {-1LL,1023LL,1025LL,32768LL,LLONG_MIN,LLONG_MAX}) {
            Rows bad=r; bad.p0=p; check(bad,32,1056,false);
        }
        for (int v : {0,-1,2,3,4}) {
            Rows bad=r; bad.gen=v; check(bad,32,1056,false);
            bad=r; bad.R=v; check(bad,32,1056,false);
            bad=r; bad.kcap=v; check(bad,32,1056,false);
            bad=r; bad.blk=v; check(bad,32,1056,false);
            bad=r; bad.ccap=v; check(bad,32,1056,false);
        }
        // No shortlist here. Only the block capacity affects the policy.
        r.blk=16; r.ccap=1024; check(r,32,1056,true);
        r.blk=INT_MAX; r.ccap=INT_MAX; check(r,32,1056,false);
        r.blk=8; r.ccap=2048; r.use_cand_mask=1; check(r,32,1056,false);
    }
}
"""


@unittest.skipUnless(shutil.which(dispatch.CXX), "requires a C++17 compiler")
class Index17Test(unittest.TestCase):
    def test_dispatch(self):
        src = (dispatch.SRC / "ds4_kernels.cu").read_text(encoding="utf-8")
        guard = src[src.index("static bool mi50_wave64()"):src.index("static bool mi50_decode_router(")]
        code = dispatch.harness().split("int main(int argc,", 1)[0].replace(
            "bool mi50_wave64() {return supported;}", STUB + guard) + TEST
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "dispatch"
            flags = ["-std=c++17", "-O1"]
            if os.environ.get("UBSAN") == "1":
                flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
            subprocess.run([dispatch.CXX, *flags, "-x", "c++", "-", "-o", str(exe)],
                           input=code, text=True, check=True)
            for args in (("1","1","1",v) for v in ("1","10","0","2","")):
                self.run_flags(exe, args)
            for i in range(3):
                args = ["1"] * 4
                args[i] = "0"
                self.run_flags(exe, args)

    def run_flags(self, exe, args):
        env = os.environ.copy()
        for i, v in enumerate(args, 14):
            key = f"DS4_MI50_INDEX{i}"
            if v:
                env[key] = v
            else:
                env.pop(key, None)
        with self.subTest(flags=args):
            subprocess.run([exe, *args], env=env, check=True, timeout=10)


if __name__ == "__main__":
    unittest.main()
