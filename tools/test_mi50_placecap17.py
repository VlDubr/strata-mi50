"""CPU-only tests for the optional MI50 per-group VRAM ceiling."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"
FLAG = "DS4_MI50_PLACE_CAP17_MIB"
CAP = "28926,29050,29114,28680"
MIB = 1 << 20

CPP = r"""
#include "ds4_placement.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
using namespace strata::ds4;

struct Dev { int id; };
struct Group { std::vector<int> mem; };
struct Layer { int grp, n_exp=384, n_vram=0; bool cpu_only=false, mtp=false; };
struct cudaDeviceProp { int warpSize=64; const char* gcnArchName="gfx906:sramecc+:xnack-"; };
constexpr size_t MiB = 1ull << 20;
constexpr int cudaSuccess = 0;
int device = -1, queries = 0;
std::string mode;
int cudaGetDeviceProperties(cudaDeviceProp* p, int id) {
    ++queries;
    if (id == 1) { // Last group. Failure must also disable the first three caps.
        if (mode == "query") return 1;
        if (mode == "wave") p->warpSize = 32;
        if (mode == "arch") p->gcnArchName = "gfx9060";
        if (mode == "bare") p->gcnArchName = "gfx906";
    }
    return cudaSuccess;
}
#define CK(x) assert((x) == cudaSuccess)
void cudaSetDevice(int id) { device=id; }
int cudaMemGetInfo(size_t* free, size_t* total) {
    *total = 32768*MiB;
    *free = (device == 3 ? 29600 : 30600)*MiB;
    if (mode == "zero") *free = 500*MiB;
    return cudaSuccess;
}
size_t uma_free(int, size_t value) { return value; }
bool commit_charged(const Dev&) { return mode == "commit"; }
size_t unit(const Layer&) { return 8*MiB; }
double ucount(const Layer& l) { return double(unit(l)); }

int main(int argc, char** argv) {
    assert(argc==2);
    mode = argv[1];
    struct { bool gguf; } pk{mode!="pack"};
    struct { bool glm5; int nl, n_exp, n_mtp; } g{mode=="glm",mode=="layers"?39:40,mode=="exp"?383:384,mode=="mtp"};
    struct { int mmap_experts; bool expert_cache; int reserve_mib, max_context; double vram_experts; }
        o{mode=="mmap"?1:mode=="auto"?-1:0, mode=="cache",600,8192,mode=="fraction"?0.5:1.0};
    std::vector<Dev> devs={{2},{0},{3},{1}};
    std::vector<Group> groups={{{1}},{{2}},{{0}},{{3}}};
    if (mode=="tp") groups[3].mem.push_back(1);
    if (mode=="groups") groups.pop_back();
    if (mode=="repeat") groups[3].mem[0]=1;
    if (mode=="devices") devs.push_back({4});
    std::vector<Layer> L;
    for (int i=0;i<40;++i) L.push_back({i/10});
    double room = 100*MiB, kept = 0;
    (void)pk; (void)g;
    // Real setup, ordinary budget calculation, optional clamp, uniform placement and final fill.
    PLACE_BODY
    assert(o.reserve_mib==600);
    std::printf("queries=%d",queries);
    for (size_t group=0;group<groups.size();++group) {
        size_t used=0;
        for (const auto& layer:L) if (layer.grp==(int)group) used+=unit(layer)*layer.n_vram;
        std::printf(" %zu",used/MiB);
    }
    (void)kept;
}
"""


@unittest.skipUnless(sys.platform == "linux", "Linux HIP placement option")
class PlaceCap(unittest.TestCase):
    def test_budget(self):
        compiler = os.environ.get("CXX", "g++")
        if not shutil.which(compiler):
            self.skipTest("C++17 compiler unavailable")
        model = (SRC / "ds4_model.cu").read_text(encoding="utf-8")
        place = model[model.index("bool place_experts("):]
        start = place.rindex("#if defined(__linux__)", 0, place.index(FLAG))
        body = place[start:place.index("            if (place_global != 0)")]
        body += place[place.index("            if (!global_done)"):place.index("        if (kept > 0)")]
        self.assertLess(body.index("budget = capped;"), body.index("ds4 placecap17 group="))
        self.assertLess(body.index("ds4 placecap17 group="), body.index("double budget_t = budget;"))
        with tempfile.TemporaryDirectory() as work:
            def build(flags):
                args = [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O1",
                        "-I", str(SRC), *flags, "-x", "c++", "-", "-o", "test"]
                if os.environ.get("UBSAN") == "1":
                    args.extend(["-fsanitize=undefined", "-fno-sanitize-recover=all"])
                subprocess.run(args, cwd=work, input=CPP.replace("PLACE_BODY", body), text=True, check=True, timeout=60)

            def run(spec, mode="normal"):
                env = os.environ.copy()
                env.pop(FLAG, None)
                env.pop("DS4_UMA_GPU_RESERVE_GB", None)
                if spec is not None:
                    env[FLAG] = spec
                p = subprocess.run(["./test", mode], cwd=work, env=env, capture_output=True,
                                   text=True, check=True, timeout=5)
                return p.stdout, p.stderr

            build(["-DSTRATA_USE_HIP", "-DSTRATA_EXPERIMENTAL_GFX906"])
            ordinary = ("queries=0 30000 29000 30000 30000", "")
            self.assertEqual(run(None), ordinary)
            for bad in ("", "1,2,3", "1,2,3,4,", "1,2,3,4,5", "1,,3,4", "0,2,3,4", "1,2,3,00",
                        "1,02,3,4", "1,-2,3,4", "+1,2,3,4", "1 ,2,3,4", "1,2,3, 4", "1,2,3,4\n",
                        "1,2,3,65537", "1,2,3,4.0", "1,2,3,"+"9"*512):
                self.assertEqual(run(bad), (ordinary[0], "ds4 placecap17 ignored=invalid\n"))
            for mode in ("pack", "glm", "layers", "exp", "mtp", "mmap", "auto", "cache", "tp",
                         "groups", "devices", "repeat", "arch", "wave", "query"):
                before, _ = run(None, mode)
                after, message = run(CAP, mode)
                self.assertEqual(after.split()[1:], before.split()[1:], mode)
                self.assertEqual(message, "ds4 placecap17 ignored=unsupported\n", mode)
            for mode, spec, available in (
                ("normal", CAP, [30000, 29000, 30000, 30000]),
                ("bare", "1,65536,3,4", [30000, 29000, 30000, 30000]),
                ("fraction", CAP, [15000, 14500, 15000, 15000]),
                ("commit", CAP, [100, 0, 0, 0]),
                ("zero", CAP, [0]*4),
            ):
                caps = list(map(int, spec.split(",")))
                expected = [min(n, c) for n, c in zip(available, caps)]
                lines = [f"ds4 placecap17 group={i} gpu={gpu} available={available[i]*MIB} "
                         f"cap={caps[i]*MIB} effective={expected[i]*MIB}\n"
                         for i, gpu in enumerate([0, 3, 2, 1])]
                self.assertEqual(run(spec, mode), ("queries=4 "+" ".join(str(x//8*8) for x in expected),
                                                   "".join(lines)), mode)
            for flags in ([], ["-DSTRATA_USE_HIP"], ["-DSTRATA_EXPERIMENTAL_GFX906"]):
                build(flags)
                self.assertEqual(run(CAP), ordinary)


if __name__ == "__main__":
    unittest.main()
