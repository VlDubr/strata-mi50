#!/usr/bin/env python3
"""Exhaustive host replay of the two-row MI50 IQ grouping helper.

CXX=g++ UBSAN=1 python3 tools/test_mi50_win17_group.py
CXX=clang++ UBSAN=1 python3 tools/test_mi50_win17_group.py
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50/ds4_iq_hip_mi50.inc"
CXX = os.environ.get("CXX", "c++")

TEST = r"""
#include <cassert>
#include <cstdint>
#define __device__
#define __forceinline__ inline
// HELPER

constexpr int entries[] = {0,1,2,3,4,8,9,10,11,12};
int label[16], cases;

void check(unsigned long long low) {
    // All nonzero addresses collide in the low word. Never dereference them.
    unsigned long long plan[16];
    int head[2][11] = {};
    for (auto& p : plan) p = (1ULL << 32) | low; // stale padding aliases winner 1
    for (int e : entries) {
        int id = label[e];
        plan[e] = id ? (static_cast<unsigned long long>(id) << 32) | low : 0;
        int& h = head[e / 8][id];
        if (id && !h) h = e + 1;
    }

    int expected_pairs = 0, pairs = 0, count[16] = {};
    for (int id = 1; id <= 10; ++id)
        expected_pairs += head[0][id] && head[1][id];
    for (int group = 0; group < 10; ++group) {
        const uint8_t* blob = nullptr;
        int first = -2, second = -2;
        bool active = plan_pair17(plan, group, blob, first, second);
        const int e = entries[group], id = label[e];
        const int a = head[0][id] - 1, b = head[1][id] - 1;
        assert(active == (id != 0 && !(e == b && a >= 0)));
        if (!active) continue;
        assert(reinterpret_cast<uintptr_t>(blob) == plan[e]);
        assert(first == e);
        assert(second == (e == a ? b : -1));
        ++count[first];
        if (second >= 0) {
            ++count[second];
            ++pairs;
        }
    }
    assert(pairs == expected_pairs);
    for (int e = 0; e < 16; ++e) assert(count[e] == (label[e] != 0));
}

// Restricted growth strings with a distinguished null class. Every equality
// pattern of the ten picks occurs once, including all duplicate positions.
void enumerate(int i, int used) {
    if (i == 10) {
        check(0);
        check(0xdeadbe00);
        ++cases;
        return;
    }
    for (int id = 0; id <= used + 1; ++id) {
        label[entries[i]] = id;
        enumerate(i + 1, id > used ? id : used);
    }
}

int main() {
    static_assert(sizeof(uintptr_t) == 8);
    enumerate(0, 0);
    assert(cases == 678570); // Bell(11)
}
"""


@unittest.skipUnless(shutil.which(CXX), "requires a C++17 compiler")
class Win17GroupTest(unittest.TestCase):
    def test_pair_coverage(self):
        source = SRC.read_text(encoding="utf-8")
        start = source.index("__device__ __forceinline__ bool plan_pair17(")
        helper = source[start:source.index("\n}", start) + 2]
        flags = ["-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas"]
        if os.environ.get("UBSAN") == "1":
            flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
        with tempfile.TemporaryDirectory(prefix="strata-win17-") as tmp:
            binary = Path(tmp) / "probe"
            subprocess.run([CXX, *flags, "-x", "c++", "-", "-o", str(binary)],
                           input=TEST.replace("// HELPER", helper), text=True, check=True)
            subprocess.run([str(binary)], cwd=tmp, timeout=30, check=True)


if __name__ == "__main__":
    unittest.main()
