#!/usr/bin/env python3
"""Compare the MI50 sub8 implementations against generic Q5_K.

python3 tools/mi50_wq17.py --emit /tmp/wq17.cu
hipcc -std=c++17 -O3 -x hip --offload-arch=gfx906 -DSTRATA_USE_HIP=1 \
 -DSTRATA_EXPERIMENTAL_GFX906=1 -Iengine/include/strata/hip_compat \
 -Iengine/include -Iengine/third_party/ggml /tmp/wq17.cu -o /tmp/wq17
DS4_MI50_SUB8=2 /tmp/wq17 0 9 32
"""
import argparse
from pathlib import Path

import mi50_gemv12 as base


ROOT = Path(__file__).resolve().parents[1]


def one(s, original, new):
    if s.count(original) != 1:
        raise ValueError(f"{s.count(original)} matches for {original!r}")
    return s.replace(original, new)


LAUNCH = r"""
template<int NC, int K>
void original17(const Jobs& jobs, int nj, int n) {
    mi50_sub8::launch<NC, K,NC == 1 ? 64 : 128, true>(jobs, nj, n, nullptr);
}
template<int NC>
void selected17(const Jobs& jobs, int nj, int n) {
    if (!mi50_sub8::dispatch<NC>(jobs, nj, n, nullptr)) std::exit(4);
}
"""
CASES = r"""
    if (!mi50_gemv::eligible(jobs, nj, n, NC) || mi50_sub8::mode() != 2) {
        std::fprintf(stderr,"expected eligible shape and DS4_MI50_SUB8=2\n"); std::exit(4);
    }
    std::vector<Trial> cases = {
        {"sub8-original",original17<NC, K>,{}},
        {"sub8-mode2",selected17<NC>,{}},
        {"generic",submit<NC,kThreads,-1>,{}},
    };
"""


def gpu(inc):
    src = base.source(ROOT/"engine", selected=True)
    marker = "template<int K, int NC>\nvoid test("
    src = one(src, marker, inc + LAUNCH + marker)
    src = one(src, base.SELECTED, CASES)
    src = one(src, "mode-threads-mask median min max delta", "mode median min max vs_original")
    return "\n".join(line for line in src.splitlines() if not line.startswith("    test<")
                     or '"wq_b"' in line or '"w2"' in line) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", type=Path, required=True)
    opt = parser.parse_args()
    inc = (ROOT / "engine/src/dsv41_mi50/ds4_sub8_hip.inc").read_text(encoding="utf-8")
    opt.emit.write_bytes(gpu(inc).encode())
