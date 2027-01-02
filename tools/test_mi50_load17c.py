#!/usr/bin/env python3
"""Replay the CPU arena copy loop with synthetic files and advisory calls."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


root = Path(__file__).resolve().parents[1]
src = (root / "engine/src/dsv41_mi50/ds4_model.cu").read_text(encoding="utf-8")
# Exercise the stock copy and the anonymous retry. The registered path
# and the failures leading to this same retry have a separate host harness.
a = src.rindex("#if defined(__linux__)", 0, src.index("        size_t release_prefix17 = 0;"))
b = src.rindex("#if defined(__linux__)", a, src.index("        if (use_file17) {", a))
cpp = r"""
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
constexpr uint64_t G = 1ull << 30;
struct Layer {
    int il;
    uint64_t blob;
    int mx_file[3] = {0, 1, 2};
    uint64_t mx_off[3] = {0, 13, 27}, mx_stride[3] = {4*G,4*G,4*G};
};
size_t mx_part_bytes(const Layer& l, int r) { return r == 2 ? l.blob-2*G : G; }
int mx_n(int) { return 1; }
size_t mx_row_b(const Layer& l, int r) { return mx_part_bytes(l,r); }
double now_ms() { return 1.; }
std::vector<Layer> L;
std::atomic<int> reads[13]{}, drops[13]{};
int bad_id;
struct Pack {
    bool gguf = true, direct_reads = false;
    int fds[3] = {10,11,12};
    bool read_at(int r,uint64_t off,uint64_t n,uint8_t* dst) {
        const int e = int(off/(4*G));
        assert(off%(4*G) == L.at(e).mx_off[r] && n == mx_part_bytes(L[e],r));
        assert(reads[e]++ == r);
        if (e == bad_id && r == 1) return false;
        *dst = uint8_t(3*e+r);
        return true;
    }
};
namespace os {
void advise(int fd, uint64_t off, uint64_t n, bool need) {
    const int e = int(off/(4*G)), r = fd-10;
    assert(!need && e != bad_id && reads[e] == 3 && drops[e]++ == r);
    assert(off%(4*G) == L.at(e).mx_off[r] && n == mx_part_bytes(L[e],r));
}
}
struct Job { int layer, e, slot; };
bool run(int mode, std::string& err) {
    Pack pk;
    struct Options { bool expert_cache=false, verbose=false; int mmap_experts=0; std::string ram_stripe; } o;
    [[maybe_unused]] struct Shape { int dim=5120, ff=2304, n_exp=384, nl=40; } g;
    [[maybe_unused]] const bool ram_tier = mode==4, huge_arena = mode==5;
    [[maybe_unused]] const uint64_t avail = mode==6 ? 150*G : mode==7 ? ~uint64_t{0} : mode==8 ? 110*G : 100*G;
    const int NH=1;
    constexpr bool use_file17=false;
    const double t0=0;
    o.expert_cache=mode==1;
    o.mmap_experts=mode==2;
    pk.direct_reads=mode==3;
    bad_id=mode==10 ? 0 : -1;
    std::vector<Job> jobs;
    std::array<int,3> cp_lay[13];
    uint8_t ram_part[13][1][3]{};
    for (int i=0;i<13;++i) {
        jobs.push_back({i,i,12-i});
        reads[i]=drops[i]=0;
        cp_lay[i]={0,1,2};
    }
    std::vector<int> hot(mode==9 ? 14 : 13);
""" + src[a:b] + r"""
    for (int i=0;i<13;++i)
        for (int r=0;r<3;++r) assert(ram_part[12-i][0][r]==3*i+r);
    return true;
}
int main(int argc, char**) {
    assert(argc==1 || argc==2);
    // 3 + 5 + eleven 4 GiB jobs. At 100 GiB, leave 32 GiB.
    for (int i=0;i<13;++i) L.push_back({i,(i==0 ? 3 : i==1 ? 5 : 4)*G});
    for (int mode=0;mode<=10;++mode) {
        std::string err;
        assert(run(mode,err)==(mode!=10));
        if (mode==10) { assert(!err.empty()); continue; }
        const int prefix = argc==1 ? 0 : mode==0 ? 5 : mode==8 ? 3 : 0;
        for (int i=0;i<13;++i) {
            assert(reads[i]==3);
            assert(drops[i]==(i<prefix ? 3 : 0));
        }
    }
}
"""


class TestLoad17C(unittest.TestCase):
    def test_completed_prefix_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "probe"
            flags = ["-O1", "-Wall", "-Wextra", "-Werror", "-std=c++17", "-pthread"]
            if os.getenv("UBSAN") == "1":
                flags.extend(["-fsanitize=undefined", "-fno-sanitize-recover=all"])
            for defines in ([], ["-DSTRATA_USE_HIP", "-DSTRATA_EXPERIMENTAL_GFX906"]):
                subprocess.run([os.environ.get("CXX", "c++"), *flags, *defines, "-x", "c++", "-", "-o", str(exe)],
                               input=cpp, text=True, check=True)
                for base, opt in [("1","1"), ("0","1"), ("1","0"), ("1","1x")]:
                    active = defines and os.sys.platform.startswith("linux") and base == opt == "1"
                    env = dict(os.environ, DS4_MI50_LOAD17=base, DS4_MI50_LOAD17C=opt)
                    subprocess.run([str(exe)] + (["on"] if active else []), check=True, timeout=30, env=env)


if __name__ == "__main__":
    unittest.main()
