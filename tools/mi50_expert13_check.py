#!/usr/bin/env python3
"""Replay the MI50 expert screens on a CPU, including the actual trial lists."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

if __package__:
    from . import mi50_expert13 as subject, mi50_expert13_gate as gate, test_mi50_gpu11 as replay
else:
    import mi50_expert13 as subject
    import mi50_expert13_gate as gate
    import test_mi50_gpu11 as replay

SIMULATE = r"""
int projection_rows;
template<class A>
void strata_ds4_launch(void (*kernel)(A), dim3 grid, int nt, int shared, cudaStream_t stream, const A& a) {
    assert(!stream && !shared && grid.y == 1 && grid.x > 0 && projection_rows % grid.x == 0);
    const int rows = projection_rows / grid.x;
    assert(rows > 0 && 32 % rows == 0 && (nt == 32 * rows || nt == 16 * rows));
    blockDim.x = nt;
    for (int i = 32; i > 0; i -= rows) {
        blockIdx.x = (projection_rows - i) / rows;
        // A replay pass propagates one cross-lane shuffle or LDS load.
        for (int pass = 0; pass < 9; ++pass) {
            ++epoch;
            for (threadIdx.x = 0; threadIdx.x < nt; ++threadIdx.x) kernel(a);
        }
    }
}

"""

COMPARE = r"""
        for (size_t j = 1; j < cases.size(); ++j) {
            std::fill(got.begin(), got.end(), -1000.f);
            a.h = a.part = got.data();
            cases[j].run(a, 1);
            if (std::memcmp(got.data(), ref.data(), got.size() * sizeof(float))) {
                std::fprintf(stderr, "mismatch T=%d NE=%d entries=%d %s\n", T, NE, size, cases[j].name);
                std::abort();
            }
        }
        std::printf("T=%d NE=%d entries=%d: %zu exact variants\n", T, NE, size, cases.size() - 1);
    }
}
"""


def harness(args):
    part = replay.sweep.part
    generated = (gate.source(replay.ENGINE) if args.gate else
                 subject.source(replay.ENGINE, packed=args.packed, selected=args.selected))
    kernels = part(generated, "constexpr int kQ5_K =", "void check(hipError_t err)")
    kernels = kernels.replace("#if defined(__gfx906__)\nusing Weight", "#if 0\nusing Weight")
    kernels = kernels.replace("#if defined(__gfx906__) &&", "#if 0 &&")
    kernels = kernels.replace("#if defined(__gfx906__)", "#if 1")
    launcher = part(generated, "using namespace mi50_iq;", "template<int T, int NE>\nvoid screen(")
    test = part(replay.CHECK, "template<int T, int NE>\nvoid test()", "#define TRY(nt,w)")
    test = test.replace("i % n >= n - 16", "i % n >= n - 32")
    cases = gate.CASES if args.gate else subject.SELECTED if args.selected else subject.PACKED if args.packed else subject.CASES
    test = test.replace("    std::mt19937 gen", cases + "    std::mt19937 gen")
    test = test.replace("simulate<T, NE, 256, false>(a, true, ref.data());",
                        "projection_rows = n; a.h = a.part = ref.data(); cases[0].run(a, 1);")
    types = ("kIQ2_XS", "kIQ2_XXS") if args.gate else ("kQ3_K",)
    if args.selected:
        types += ("kIQ2_XS", "kIQ2_XXS")
    main = "int main() {\n" + "".join(f"    test<{t}, 1>(); test<{t}, 2>();\n" for t in types) + "}\n"
    prelude = replay.PRELUDE.replace(part(replay.PRELUDE, "int expected_grid;", "struct uint2 {"), "")
    return prelude + SIMULATE + kernels + launcher + test + COMPARE + main


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--gate", action="store_true", help="IQ2_XS and IQ2_XXS sweep")
    mode.add_argument("--packed", action="store_true", help="early Q8 loads and packed Q3_K alternatives")
    mode.add_argument("--selected", action="store_true", help="final production IQ2 and Q3_K paths")
    opt = ap.parse_args()
    with tempfile.TemporaryDirectory() as d:
        exe = Path(d) / "replay"
        flags = ["-fsanitize=undefined", "-fno-sanitize-recover=all"] if os.environ.get("UBSAN") else []
        subprocess.run([replay.CXX, "-std=c++17", "-O1", "-fno-strict-aliasing", "-ffp-contract=off",
                        *flags, "-I", replay.ENGINE / "include", "-x", "c++", "-", "-o", str(exe)],
                       input=harness(opt), text=True, check=True)
        subprocess.run([exe], check=True)
