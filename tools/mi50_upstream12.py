#!/usr/bin/env python3
"""Compare the original Q5_K kernels with the HIP reference and DS4_MI50_GEMV=3.

python3 tools/mi50_upstream12.py --emit /tmp/upstream12.cu
hipcc -std=c++17 -O3 -x hip --offload-arch=gfx906 -DSTRATA_USE_HIP=1 \
    -DSTRATA_EXPERIMENTAL_GFX906=1 -Iengine/include/strata/hip_compat \
    -Iengine/include -Iengine/third_party/ggml /tmp/upstream12.cu -o /tmp/upstream12
/tmp/upstream12 0

The inputs follow mi50_gemv12.py --selected, including its 16,384-row head.
The original dispatcher uses pair for multiples of four Q5_K blocks and
sub8 otherwise. Also time sub8 on the pair shapes as a separate experiment.
Report finite differences without stopping. Invalid outputs and corrupted
guard bands are fatal.
"""
import argparse
from pathlib import Path

if __package__:
    from . import mi50_gemv12 as gemv
else:
    import mi50_gemv12 as gemv


def source(engine):
    upstream = (engine / "src/dsv41/ds4_iq.cu").read_text(encoding="utf-8")
    start = upstream.index("__device__ __forceinline__ float sub8_sum(")
    kernels = upstream[start:upstream.index("// Coalesced 8-lane/row Q1_0", start)]
    # Reuse the two production paths and the exact fixture, down to the
    # interleaved output strides. HIP compatibility supplies dp4a and shfl.
    selected = gemv.source(engine, selected=True)
    prefix, fixture = selected.split("template<int K, int NC>\nvoid test(")
    setup, rest = fixture.split(gemv.SELECTED)
    timing = rest[rest.index("    hipEvent_t start, stop;"):rest.index("    const float ref_us")]
    tail = rest[rest.index("    std::fflush(stdout);"):]
    timing = timing.replace("std::shuffle(order.begin(), order.end(), rng);", SHUFFLE)
    tail = tail.replace('    std::puts("matrix NC nj n k mode-threads-mask median min max delta");',
                        '    std::puts("matrix NC nj n k mode median min max vs_HIP vs_GEMV3 parity_vs_HIP");')
    return "\n".join((prefix, kernels, LAUNCH, "template<int K, int NC>\nvoid test(" + setup,
                      gemv.SELECTED, VALIDATE, timing, REPORT, tail))


LAUNCH = r"""
template<int NC, bool Pair>
void original(const Jobs& jobs, int nj, int n) {
    // Same geometry as mv_nc<kQ5_K> for 1 and 2 columns in dsv41/ds4_iq.cu.
    if constexpr (Pair) {
        constexpr int rows = kWarps * 2;
        const dim3 grid((n + rows - 1) / rows, nj);
        strata_ds4_launch(mv_q5k_pair_kernel<NC, 2, 4>, grid, kThreads, 0, nullptr, jobs);
    } else {
        const dim3 grid((n + 15) / 16, nj);
        strata_ds4_launch(mv_q5k_sub8_kernel<NC, 40, 6>, grid, 128, 0, nullptr, jobs);
    }
}

struct Error {
    int different = 0;
    double max_abs = 0;
};
"""

VALIDATE = r"""
    constexpr bool pair = (K / 256) % 4 == 0;
    for (int j = 0; j < nj; ++j)
        if (((uintptr_t) jobs.j[j].w | (uintptr_t) jobs.j[j].xq | jobs.j[j].ld) & 15u) std::exit(4);
    if constexpr (pair) cases.push_back({"upstream-pair", original<NC, true>, {}});
    cases.push_back({pair ? "extra-sub8" : "upstream-sub8", original<NC, false>, {}});
    std::vector<Error> errors(cases.size());
    for (size_t j = 0; j < cases.size(); ++j) {
        Trial& t = cases[j];
        check(hipMemset(y, 0xff, bytes));
        t.run(jobs, nj, n);
        check(hipGetLastError());
        check(hipMemcpy(got.data(), y, bytes, hipMemcpyDeviceToHost));
        if (!j) ref = got;
        for (size_t i = 0; i < got.size(); ++i) {
            const bool guard = i < pad || i >= pad + outputs;
            if (guard ? got[i] != 0xffffffffu : (got[i] & 0x7f800000u) == 0x7f800000u) {
                std::fprintf(stderr, "%s %s NC=%d %s at %zu: %08x\n", label, t.mode, NC,
                             guard ? "guard corruption" : "nonfinite or missing output", i, got[i]);
                std::exit(2);
            }
            if (got[i] == ref[i]) continue;
            float a, b;
            std::memcpy(&a, &ref[i], sizeof(a));
            std::memcpy(&b, &got[i], sizeof(b));
            ++errors[j].different;
            errors[j].max_abs = std::max(errors[j].max_abs, std::abs(double(a) - double(b)));
        }
    }
    // Additional candidates must not change the RNG state for the next matrix.
    auto schedule_rng = rng;
    size_t selected_order[] = {0, 1};
"""

SHUFFLE = r"""std::shuffle(order.begin(), order.end(), schedule_rng);
        std::shuffle(selected_order, selected_order + 2, rng);"""

REPORT = r"""
    const float ref_us = cases[0].times[rounds / 2], selected_us = cases[1].times[rounds / 2];
    for (size_t j = 0; j < cases.size(); ++j) {
        const Trial& t = cases[j];
        const float us = t.times[rounds / 2];
        const Error& e = errors[j];
        std::printf("%-10s %d %d %5d %4d %-14s %9.3f %9.3f %9.3f %+.2f%% %+.2f%% "
                    "%s different=%d/%d max_abs=%.9g\n", label, NC, nj, n, K, t.mode,
                    us, t.times.front(), t.times.back(), 100*(us/ref_us-1), 100*(us/selected_us-1),
                    e.different ? "NOT_BIT_EXACT" : "BIT_EXACT", e.different, outputs, e.max_abs);
    }
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--emit", type=Path, required=True)
    args = ap.parse_args()
    args.emit.write_text(source(args.root / "engine"), encoding="utf-8")
