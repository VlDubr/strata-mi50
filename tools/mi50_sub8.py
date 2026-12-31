#!/usr/bin/env python3
"""Time exact eight-lane Q5_K GEMV against DS4_MI50_GEMV=3 on gfx906 wave64.

python3 tools/mi50_sub8.py --emit /tmp/sub8.cu
hipcc -std=c++17 -O3 -x hip --offload-arch=gfx906 -DSTRATA_USE_HIP=1 \
    -DSTRATA_EXPERIMENTAL_GFX906=1 -Iengine/include/strata/hip_compat \
    -Iengine/include -Iengine/third_party/ggml /tmp/sub8.cu -o /tmp/sub8
/tmp/sub8 0

The selected kernel is the timing baseline. Require bitwise equality with
it for the old HIP kernel and all candidates, including both guard bands.
"""
import argparse
from pathlib import Path

if __package__:
    from . import mi50_gemv12 as gemv
else:
    import mi50_gemv12 as gemv


def source(engine):
    inc = (engine / "src/dsv41_mi50/ds4_sub8_hip.inc").read_text(encoding="utf-8")
    # Keep the measured sub8rot translation unit independent of the runtime
    # opt-in. The benchmark launches every specialization explicitly.
    inc = inc[:inc.index("\ninline bool enabled() {")] + inc[inc.index("}  // namespace mi50_sub8"):]
    selected = gemv.source(engine, selected=True)
    prefix, fixture = selected.split("template<int K, int NC>\nvoid test(")
    setup, rest = fixture.split(gemv.SELECTED)
    # Keep the inputs identical to --selected and the original upstream probe.
    # Unrelated shapes only advance the random stream, without any GPU work.
    for k in (4096, 8192, 5120):
        rest = rest.replace(f"test<{k}, NC>(", f"skip<{k}, NC>(")
    rest = rest.replace("std::shuffle(order.begin(), order.end(), rng);",
                        "std::shuffle(order.begin(), order.end(), schedule_rng);\n"
                        "        advance_order(rng);")
    rest = rest.replace("mode-threads-mask median min max delta", "mode median min max vs_GEMV3")
    return "\n".join((prefix, inc, LAUNCH, "template<int K, int NC>\nvoid test(" + setup, CASES, rest))


LAUNCH = r"""
template<int NC, int K, int NT, bool Stage>
void candidate(const Jobs& jobs, int nj, int n) {
    if (!mi50_gemv::eligible(jobs, nj, n, NC) || jobs.j[0].k != K) std::exit(4);
    mi50_sub8::launch<NC, K, NT, Stage>(jobs, nj, n, nullptr);
}

void advance_order(std::mt19937& rng) {
    size_t pair[] = {0, 1};
    std::shuffle(pair, pair + 2, rng);
}

template<int K, int NC>
void skip(const char*, int n, int nj, int rounds, int, std::mt19937& rng) {
    const size_t blocks = (size_t) n * nj * (K / 256);
    const size_t inputs = K * NC * (nj == 8 ? nj : 1);
    rng.discard(blocks * (176 + 2) + inputs + inputs / 32);
    for (int i = -1; i < rounds; ++i) advance_order(rng);
}
"""

CASES = r"""
    std::vector<Trial> cases = {
        {"GEMV3", submit<NC, kThreads, -2>, {}},
        {"old-HIP", submit<NC, kThreads, -1>, {}},
        {"sub8-lds128", candidate<NC, K, 128, true>, {}},
        {"sub8-lds64", candidate<NC, K, 64, true>, {}},
        {"sub8-direct128", candidate<NC, K, 128, false>, {}},
    };
    auto schedule_rng = rng;
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--emit", type=Path, required=True)
    args = ap.parse_args()
    args.emit.write_text(source(args.root / "engine"), encoding="utf-8")
