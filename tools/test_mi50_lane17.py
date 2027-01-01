#!/usr/bin/env python3
"""Check MI50 service-thread affinity without changing the test process affinity."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

CXX = os.environ.get("CXX", "c++")
MODEL = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50/ds4_model.cu"

TEST = r'''
#include <algorithm>
#include <cassert>
#include <cstring>
#include <sched.h>
#include <string>
#include <vector>

static cpu_set_t allowed, target;
static bool fail_get, fail_set;
static int attempts;
static int get_mask(int pid, size_t n, cpu_set_t* out) {
    assert(!pid && n == sizeof *out);
    *out = allowed;
    return fail_get ? -1 : 0;
}
static int set_mask(int pid, size_t n, const cpu_set_t* mask) {
    assert(!pid && n == sizeof *mask);
    ++attempts;
    target = *mask;
    return fail_set ? -1 : 0;
}
#define sched_getaffinity get_mask
#define sched_setaffinity set_mask
@PIN@

struct Core { std::vector<int> cpus; };
int partner(int threads, std::string lane_name, std::vector<std::vector<Core>> core_threads,
            std::vector<std::vector<int>> cores = {{2,3}}) {
    struct { int cpu_threads; } o{threads};
    const int core = 2;
    @PICK@
    return sibling;
}
int main() {
    const std::vector<std::vector<Core>> good = {{{{2,18}},{{3,19}}}};
    assert(partner(2, "cores", good) == 18);
    assert(partner(0, "cores", good) == -1);
    assert(partner(2, "smt", good) == -1);
    assert(partner(2, "cores", good, {{2,18}}) == -1);
    assert(partner(2, "cores", {}) == -1);
    assert(partner(2, "cores", {{{{2}}}}) == -1);
    assert(partner(2, "cores", {{{{2,18}}},{{{3,19}}}}) == -1);
    CPU_ZERO(&allowed);
    CPU_SET(2, &allowed);
    assert(!pin_service17(2,18,"1") && !pin_service17(2,18,"2"));
    CPU_SET(18, &allowed);
    assert(!pin_service17(2,18,nullptr) && !pin_service17(2,18,"0") && !pin_service17(2,18,"1x"));
    assert(!pin_service17(2,2,"1") && !pin_service17(-1,18,"1") && !pin_service17(2,CPU_SETSIZE,"1"));
    fail_get = true;
    assert(!pin_service17(2,18,"1") && !attempts);
    fail_get = false;
#ifdef STRATA_EXPERIMENTAL_GFX906
    assert(pin_service17(2,18,"1") && CPU_EQUAL(&allowed,&target));
    assert(pin_service17(2,18,"2") && CPU_COUNT(&target)==1 && CPU_ISSET(18,&target));
    fail_set = true;
    assert(!pin_service17(2,18,"1") && attempts==3);
#else
    (void) get_mask; (void) set_mask;
    assert(!pin_service17(2,18,"1") && !attempts);
#endif
}
'''


@unittest.skipUnless(sys.platform == "linux" and shutil.which(CXX), "requires Linux and a C++17 compiler")
class Lane17(unittest.TestCase):
    def test_leader_mask(self):
        cpp = MODEL.read_text(encoding="utf-8")
        pin = cpp.index("static bool pin_service17(")
        pick = cpp.index("int sibling = -1;", cpp.index("ahead_for.assign(L.size()"))
        code = TEST.replace("@PIN@", cpp[pin:cpp.index("\n}", pin)+2])
        code = code.replace("@PICK@", cpp[pick:cpp.index("service = std::thread", pick)])
        flags = ["-std=c++17", "-Wall", "-Wextra", "-Werror", "-O1"]
        if os.environ.get("UBSAN") == "1":
            flags.extend(["-fsanitize=undefined", "-fno-sanitize-recover=all"])
        for macros in ([], ["-DSTRATA_USE_HIP", "-DSTRATA_EXPERIMENTAL_GFX906"]):
            with self.subTest(macros=macros), tempfile.TemporaryDirectory() as d:
                exe = str(Path(d) / "probe")
                subprocess.run([CXX, *flags, *macros, "-x", "c++", "-", "-o", exe],
                               input=code, text=True, check=True)
                subprocess.run([exe], check=True, timeout=20)


if __name__ == "__main__":
    unittest.main()
