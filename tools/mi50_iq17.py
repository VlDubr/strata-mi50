#!/usr/bin/env python3
"""Probe DS4_MI50_IQ17: opt-in Q3_K down lookahead decode expert, gfx906 only.

The emitted program links the real engine sources (ds4_iq_hip_mi50.inc, ds4_iq_hip_decode.inc, ds4_expert13.inc and
engine/src/dsv41_mi50/ds4_iq17_expert.hpp, pasted verbatim) and, for 5120 x 2304, NE 1 and 2 (5 groups; 9 and 7 groups
with 2 and 3 paired entries), times the production expert13 kernel ("expert13", mi50_iq::launch_expert13) against the
two production down17 specializations ("down17", reached through mi50_iq17::launch_expert with DS4_MI50_IQ17=1:
depth 3 for NE 1, depth 1 for NE 2). The down17 output is compared word for word with expert13 before any timing; a
mismatch exits 1. Timings are hipEvent medians of --samples rounds x --launches calls, rounds shuffled.

    python3 tools/mi50_iq17.py --emit /tmp/iq17.cu
    python3 tools/mi50_iq17.py --run 1            # build with hipcc and run on GPU 1 (an idle gfx906)
    # by hand:
    hipcc -O3 -std=c++17 -x hip --offload-arch=gfx906 -DSTRATA_USE_HIP=1 -DSTRATA_EXPERIMENTAL_GFX906=1 \
        -Iengine/include/strata/hip_compat -Iengine/include -Iengine/third_party/ggml /tmp/iq17.cu -o /tmp/iq17
    /tmp/iq17 1 7 32

Engine A/B (decode tok/s on the same build): DS4_MI50_EXPERT13=1 with DS4_MI50_IQ17 unset vs 1 (the deployed
environment is deploy/mi50/dsv41-perf-env.json).
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

if __package__:
    from . import mi50_expert13 as base
else:
    import mi50_expert13 as base

HEADER = "src/dsv41_mi50/ds4_iq17_expert.hpp"

TRIALS = r"""
    std::vector<Trial> cases = {
        {"expert13", selected<T, NE>, {}},
        {"down17", iq17<T, NE>, {}},
    };
"""
WRAPPER = r"""
template<int T, int NE>
void iq17(Args a, int n) {
    static_assert(T == kQ3_K);
    mi50_iq17::launch_expert<T, NE>(a, n, nullptr);
}
"""
MAIN = "int main(int argc, char** argv) {\n"
SETENV = MAIN + '    setenv("DS4_MI50_IQ17", "1", 1);\n'
GATE_TESTS = ('#if !QUAD_ONLY\n'
              '    test<kIQ2_XXS>("IQ2_XXS", samples, launches);\n'
              '    test<kIQ2_XS>("IQ2_XS", samples, launches);\n'
              '#endif\n')


def source(engine):
    unit = base.source(engine, selected=True)
    header = (engine / HEADER).read_text(encoding="utf-8").replace("#pragma once", "")
    for needle in (base.SELECTED, MAIN, GATE_TESTS, "#define QUAD_ONLY", "struct Trial {"):
        if unit.count(needle) != 1:
            raise SystemExit("emitter out of date: %r matches %d times" % (needle[:40], unit.count(needle)))
    unit = unit.replace(base.SELECTED, TRIALS)
    unit = unit.replace(MAIN, SETENV)
    unit = unit.replace(GATE_TESTS, "")
    unit = unit.replace("struct Trial {", WRAPPER + "\nstruct Trial {")
    unit = unit.replace("#define QUAD_ONLY", header + "\n#define QUAD_ONLY")
    return unit


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--emit", type=Path, help="write the standalone .cu source")
    group.add_argument("--run", type=int, metavar="DEVICE", help="build with hipcc and run on a gfx906 device")
    ap.add_argument("--samples", type=int, default=7, help="odd number of measured rounds")
    ap.add_argument("--launches", type=int, default=32)
    ap.add_argument("--hipcc", default=shutil.which("hipcc") or "/opt/rocm/bin/hipcc")
    opt = ap.parse_args(argv)
    if opt.samples < 1 or opt.samples % 2 == 0 or opt.launches < 1:
        ap.error("use an odd positive sample count and a positive launch count")
    engine = opt.root.resolve()
    if (engine / "engine").is_dir():
        engine = engine / "engine"
    text = source(engine)
    if opt.emit:
        opt.emit.write_text(text, encoding="utf-8")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        cu, exe = Path(tmp) / "iq17.cu", Path(tmp) / "iq17"
        cu.write_text(text, encoding="utf-8")
        build = [opt.hipcc, "-O3", "-std=c++17", "-x", "hip", "--offload-arch=gfx906", "-DSTRATA_USE_HIP=1",
                 "-DSTRATA_EXPERIMENTAL_GFX906=1", "-I%s" % (engine / "include/strata/hip_compat"),
                 "-I%s" % (engine / "include"), "-I%s" % (engine / "third_party/ggml"), str(cu), "-o", str(exe)]
        subprocess.run(build, check=True)
        return subprocess.run([str(exe), str(opt.run), str(opt.samples), str(opt.launches)]).returncode


if __name__ == "__main__":
    sys.exit(main())
