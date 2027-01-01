#!/usr/bin/env python3
"""Replay MI50 expert dispatch and Q8 staging addresses on the CPU."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

if __package__:
    from . import mi50_chunk14 as probe
else:
    import mi50_chunk14 as probe


ROOT = Path(__file__).resolve().parents[1]
CXX = os.environ.get("CXX") or shutil.which("c++") or "cl"


def harness():
    folder = ROOT / "engine/src/dsv41_mi50"
    cu = (folder / "ds4_iq.cu").read_text(encoding="utf-8")
    inc = (folder / "ds4_iq_hip_prompt.inc").read_text(encoding="utf-8")
    kernel = probe.part(inc, "void __launch_bounds__(NT) prompt_light(", "// Busy experts")
    # Each vector and scale encodes its global index. Replay the cooperative
    # writes of every lane before any reader of the current pass.
    memory = MEMORY.replace("// CONSTANTS", probe.part(kernel, "    constexpr int K =", "    const int e ="))
    memory = memory.replace("// ARRAYS", probe.part(kernel, "        __shared__ int4 activation", "        if constexpr (Stage)"))
    memory = memory.replace("// STORE", probe.part(kernel, "        if constexpr (Stage)", "        float ag[NE]"))
    memory = memory.replace("// READ", probe.part(kernel, "                const int p = ((", "#if defined(__gfx906__)"))
    return "\n".join((
        HEAD, "namespace mi50_iq {", "constexpr int kDim = 5120, kFf = 2304;",
        *(probe.part(inc, "static int " + name + "()", "\n}") + "\n}"
          for name in ("prompt14_mode", "prompt_mode", "tile_mode")),
        probe.part(inc, "enum class PromptQ8", "\n"), STUBS,
        probe.selected(cu).replace("std::abort();", "return;"),
        "using namespace mi50_iq;", memory, TEST,
    ))


HEAD = r"""
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <vector>
#define STRATA_USE_HIP 1
#define STRATA_EXPERIMENTAL_GFX906 1
#define __shared__
void __syncthreads() {}
using int4 = int;
struct { int x; } threadIdx;
constexpr int kIQ2_XXS = 16, kIQ2_XS = 17, kQ3_K = 11;
constexpr int kLightRows = 16, kThreads = 256, kWarps = 8, BN = 64;
struct dim3 {
    int x, y, z;
    dim3(int i, int j, int k = 1) : x(i), y(j), z(k) {}
};
struct SetArgs {
    int max_rows, skip_le = 16, skip_ge = 0, n_embd = 5120, n_ff = 2304, n_exp = 7;
};
using cudaStream_t = void*;
"""

STUBS = r"""
struct Launch {
    int rows, cols, threads;
    bool gate, select;
    PromptQ8 layout;
};
Launch last{};
template<int T, bool GU, int RM>
constexpr Launch prompt_tile{RM, (GU ? kFf : kDim) / BN, kThreads, GU, false, PromptQ8::Direct};
template<int T, bool GU, int NE, int NT = kThreads, bool Select = false, PromptQ8 Layout = PromptQ8::Direct>
constexpr Launch prompt_light{NE, (GU ? kFf : kDim) / (NT / 32), NT, GU, Select, Layout};
template<class... Ts>
void strata_ds4_launch(Launch op, dim3 grid, int nt, int shared, cudaStream_t s, const SetArgs& a, Ts...) {
    assert(!s && !shared && nt == op.threads && !last.rows);
    if (op.rows > 16) assert(grid.x == 1 && grid.y == op.cols && grid.z == a.n_exp);
    else assert(op.cols == grid.x && grid.y == a.n_exp && grid.z == 1);
    last = op;
}
}
"""

MEMORY = r"""
template<PromptQ8 Layout, bool GU = false, int NE = 8, int NT = 512>
void check_memory() {
    // CONSTANTS
    std::vector<int4> input(8 * kLightRows * nsb * 2);
    std::vector<float> scales(8 * kLightRows * nsb);
    std::iota(input.begin(), input.end(), 0);
    std::iota(scales.begin(), scales.end(), 0.f);
    const int4* xq = input.data();
    const float* xd = scales.data();
    for (int count = 1; count <= kLightRows; ++count)
    for (int e : {0, 1, 7})
    for (int base = 0; base < count; base += NE) {
        const int n = std::min(NE, count - base), q0 = e * kLightRows + base;
        // ARRAYS
        std::fill_n(activation, sizeof(activation) / sizeof(*activation), -1);
        std::fill_n(scale, sizeof(scale) / sizeof(*scale), -1.f);
        for (threadIdx.x = 0; threadIdx.x < NT; ++threadIdx.x) {
            // STORE
        }
        for (int kb = 0; kb < nsb; ++kb)
        for (int i = 0; i < n; i += 2) {
            // READ
            const int a = (q0 + i) * nsb + kb, b = i + 1 < n ? a + nsb : a;
            assert(l0 == 2 * a && h0 == 2 * a + 1 && l1 == 2 * b && h1 == 2 * b + 1);
            assert(d0 == a && d1 == b);
        }
    }
}
"""

TEST = r"""
template<int T, bool GU>
void check(int flags) {
    for (int rows = 1; rows <= 32; ++rows)
    for (int cutoff : {0, 17, 18, 19, 20, 23, 24, 25, 26, 32, 33, 65, 77, 201}) {
        SetArgs a{rows, 16, cutoff};
        last = {};
        deployed<T, GU>(a, nullptr, nullptr);
        assert(last.gate == GU);
        if (rows <= 16) {
            assert(last.rows == 8);
            assert(last.select == bool(GU && (flags & 2)));
            const bool planar = !GU && (flags & 2);
            assert(last.layout == (planar ? PromptQ8::Planar : PromptQ8::Direct));
            assert(last.threads == (planar ? 512 : 256));
        } else {
            const bool small = (flags & 1) && (rows <= 24 || (cutoff > 0 && cutoff <= 25));
            assert(last.rows == (small ? 24 : 32));
            a.skip_le = 0;
            last = {};
            deployed<T, GU>(a, nullptr, nullptr);
            assert(last.rows == 32);
        }
        a.n_embd = 4096;
        last = {};
        deployed<T, GU>(a, nullptr, nullptr);
        assert(!last.rows);
    }
}
int main(int argc, char** argv) {
    assert(argc == 2);
    int flags = std::atoi(argv[1]);
    check<kIQ2_XS, true>(flags);
    check<kIQ2_XXS, true>(flags);
    check<kQ3_K, false>(flags);
    check_memory<PromptQ8::Direct, true, 8, 256>();
    check_memory<PromptQ8::Direct>();
    check_memory<PromptQ8::Interleaved>();
    check_memory<PromptQ8::Planar>();
}
"""


class PromptExpertTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which(CXX), "requires a C++17 compiler")
    def test_dispatch_and_q8_addresses(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "dispatch.cpp"
            src.write_text(harness(), encoding="utf-8")
            exe = Path(d) / ("dispatch.exe" if os.name == "nt" else "dispatch")
            if Path(CXX).stem.lower() == "cl":
                args = ["/nologo", "/std:c++17", "/EHsc", "/utf-8", str(src), "/Fe:" + str(exe)]
            else:
                args = ["-std=c++17", "-O1", str(src), "-o", str(exe)]
                if os.getenv("UBSAN") == "1":
                    args += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
            subprocess.run([CXX, *args], cwd=d, check=True)
            for value in ("", "0", "1", "2", "3", "12", "invalid"):
                with self.subTest(value=value):
                    env = dict(os.environ, DS4_MI50_PROMPT14=value, DS4_MI50_TILES="3", DS4_MI50_PROMPT="3")
                    subprocess.run([exe, value if value in ("1", "2", "3") else "0"], env=env, check=True)

    def test_probe_modes(self):
        for mode in ({}, {"final": True}, {"lds": True}, {"banks": True}):
            with self.subTest(mode=mode):
                source = probe.source(ROOT, **mode)
                self.assertIn("#define strata_ds4_launch(", source)
                self.assertEqual(source.count("void __launch_bounds__(NT) prompt_light("), 1)
                self.assertEqual("void deployed(" in source, bool(mode.get("final")))


if __name__ == "__main__":
    unittest.main()
