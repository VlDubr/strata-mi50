#!/usr/bin/env python3
"""Compare staged Q5_K decode against perf12b on MI50.

python3 tools/mi50_gemv13.py --emit /tmp/gemv13.cu
hipcc -std=c++17 -O3 -x hip --offload-arch=gfx906 -DSTRATA_USE_HIP=1 \\
    -DSTRATA_EXPERIMENTAL_GFX906=1 -Iengine/include/strata/hip_compat \\
    -Iengine/third_party/ggml /tmp/gemv13.cu -o /tmp/gemv13
/tmp/gemv13 0

Each candidate must match the selected perf12b kernel bitwise, including
the two guard regions. The head sample contains 16,384 of 129,280 rows.
Use --wide for the second sweep, or --selected to compare the chosen
dispatch against perf12b and mv_kernel.
"""
import argparse
from pathlib import Path

if __package__:
    from . import mi50_gemv12 as gemv
    from . import mi50_sub8 as sub8
else:
    import mi50_gemv12 as gemv
    import mi50_sub8 as sub8


def source(engine, selected=False, wide=False):
    inc = (engine / "src/dsv41_mi50/ds4_gemv13.inc").read_text(encoding="utf-8")
    if not selected:
        # Preserve the measured translation unit independently of dispatch.
        inc = inc[:inc.index("\n// wo_b at NC=1")] + inc[inc.index("}  // namespace mi50_gemv13"):]
    baseline = gemv.source(engine, selected=True)
    prefix, fixture = baseline.split("template<int K, int NC>\nvoid test(")
    setup, rest = fixture.split(gemv.SELECTED)
    # DS4_MI50_SUB8 handles only the other two K values in perf12b.
    # Advance the generator through these shapes without running them.
    skip = sub8.LAUNCH[sub8.LAUNCH.index("void advance_order"):]
    for k in (1280, 2304):
        rest = rest.replace(f"test<{k}, NC>(", f"skip<{k}, NC>(")
    rest = rest.replace("std::shuffle(order.begin(), order.end(), rng);",
                        "std::shuffle(order.begin(), order.end(), schedule_rng);\n"
                        "        advance_order(rng);")
    rest = rest.replace("mode-threads-mask median min max delta", "threads-lanes-mode-unroll median min max vs_perf12b")
    launch, cases = (SELECT_LAUNCH, SELECT_CASES) if selected else (LAUNCH, CASES)
    if not selected:
        variants = SWEEP
        if wide:
            variants = " ".join(
                f"V({nt},{lanes},{mode},1),"
                for lanes, blocks, modes in (
                    (32, (192, 256, 320, 384, 448, 512, 640, 768), (3, 15, 31)),
                    (16, (192, 256, 320, 384), (3, 7, 15, 31)),
                )
                for nt in blocks for mode in modes
            )
        cases = cases.replace("/* variants */", variants)
    return "\n".join((prefix, inc, launch, skip, "template<int K, int NC>\nvoid test(" + setup, cases, rest))


SELECT_LAUNCH = r"""
template<int NC>
void selected13(const Jobs& jobs, int nj, int n) {
    if (!mi50_gemv13::dispatch<NC>(jobs, nj, n, nullptr)) std::exit(4);
}
"""

SELECT_CASES = r"""
    std::vector<Trial> cases = {
        {"perf12b", submit<NC, kThreads, -2>, {}},
        {"perf13", selected13<NC>, {}},
        {"mv_kernel", submit<NC, kThreads, -1>, {}},
    };
    auto schedule_rng = rng;
"""


LAUNCH = r"""
template<int NC, int K, int NT, int Lanes, int Mode, int Unroll>
void candidate(const Jobs& jobs, int nj, int n) {
    if (jobs.j[0].k != K) std::exit(4);
    mi50_gemv13::launch<NC,K,NT,Lanes,Mode,Unroll>(jobs, nj, n, nullptr);
}
"""


CASES = r"""
#define V(t,l,m,u) { #t "-" #l "-" #m "-" #u, candidate<NC,K,t,l,m,u>, {} }
    std::vector<Trial> cases = {
        {"perf12b", submit<NC, kThreads, -2>, {}},
        /* variants */
    };
#undef V
    auto schedule_rng = rng;
"""

SWEEP = """V(64,8,15,1), V(128,8,15,1), V(256,8,15,1), V(512,8,15,1),
        V(64,16,15,1), V(128,16,15,1), V(256,16,15,1), V(512,16,15,1),
        V(128,32,15,1), V(256,32,15,1), V(512,32,15,1),
        V(128,8,31,1), V(256,8,31,1), V(128,16,31,1), V(256,16,31,1),
        V(128,8,3,1), V(256,8,3,1), V(256,16,3,1),
        V(128,8,15,2), V(256,8,15,2), V(256,16,15,2), V(256,32,15,2),"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--emit", type=Path, required=True)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--selected", action="store_true")
    mode.add_argument("--wide", action="store_true")
    args = ap.parse_args()
    args.emit.write_text(source(args.root / "engine", args.selected, args.wide), encoding="utf-8")
