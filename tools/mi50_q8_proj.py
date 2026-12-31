#!/usr/bin/env python3
"""Emit a gfx906 HIP probe for the Q8_0 decode projection and its reference.

python3 -B tools/mi50_q8_proj.py --emit /tmp/q8.cu
hipcc -std=c++17 -O3 -x hip --offload-arch=gfx906 -DSTRATA_USE_HIP=1 \
    -DSTRATA_EXPERIMENTAL_GFX906=1 -Iengine/include/strata/hip_compat /tmp/q8.cu -o /tmp/q8
/tmp/q8 0 9 48
python3 -B tools/mi50_q8_proj.py --report gpu1.log gpu2.log
"""
import argparse
import math
from pathlib import Path


def source(engine, selected=False):
    folder = engine / "src/dsv41_mi50"
    cu = (folder / "ds4_gguf.cu").read_text(encoding="utf-8")
    gg = (folder / "ds4_gguf.cuh").read_text(encoding="utf-8")
    exl = (engine / "include/strata/dsv41/exl3.hpp").read_text(encoding="utf-8")
    inc = (folder / "ds4_q8_proj.inc").read_text(encoding="utf-8")
    launch = (folder / "ds4_launch.h").read_text(encoding="utf-8").replace("#pragma once", "")

    def cut(code, start, end):
        a = code.index(start)
        return code[a:code.index(end, a)]

    runner = RUNNER
    if selected:
        runner = runner.replace(cut(runner, "#define V(", "#undef V") + "#undef V", SELECTED)
        runner = runner.replace("    std::mt19937 rng(1214);",
                                '    if (setenv("DS4_MI50_Q8_PROJ", "3", 1)) return 4;\n    std::mt19937 rng(1214);')
        inc += "\n" + STUBS + "\n" + cut(cu, "template <int NC>\nvoid mv_launch(", "void mv_set(")
    else:
        # Keep the original sweep independent of subsequent tuning choices.
        inc = inc[:inc.index("// DS4_MI50_Q8_PROJ=")] + "}  // namespace mi50_q8\n"
        runner = runner.replace(cut(runner, "if constexpr (M == -2)", "if constexpr (M < 0)"), "")
    return "\n".join((
        cu.splitlines()[0], cu.splitlines()[1], launch, PRELUDE,
        "namespace x3 {", cut(exl, "constexpr int kMaxMvJobs =", "\n"), "}",
        cut(gg, "constexpr int kMxBlock =", "\n"),
        cut(cu, "constexpr int kWarps =", "// grid (max rows / 8, jobs): a warp a row"),
        cut(cu, "template <int BB>\nstruct Fetch", "// MXFP4 block i of a stage"),
        cut(cu, "// Q8_0 block i of a stage", "// grid (max rows / 8, jobs): bf16_mv_kernel"),
        inc, runner,
    ))


PRELUDE = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
namespace {
"""


STUBS = r"""
// The probe calls only f=2. Avoid the unrelated MXFP4 and BF16 kernels.
template<int NC, bool VEC, bool Q8> __global__ void mx_mv_kernel(BfJobs) {}
template<int NC, bool VEC> __global__ void bf16_mv_kernel(BfJobs) {}
"""


SELECTED = r"""
    if (!mi50_q8::enabled(NC) || !mi50_q8::eligible(jobs, nj, 1280, NC)) std::exit(4);
    std::vector<Trial> cases = {
        {"reference", submit<NC, kThreads, -1, 1>, {}},
        {"selected", submit<NC, kThreads, -2, 1>, {}},
    };
"""


RUNNER = r"""
void check(hipError_t err) {
    if (err == hipSuccess) return;
    std::fprintf(stderr, "%s\n", hipGetErrorString(err));
    std::exit(1);
}
template<class T> T* upload(const std::vector<T>& src) {
    T* dev;
    check(hipMalloc(&dev, src.size() * sizeof(T)));
    check(hipMemcpy(dev, src.data(), src.size() * sizeof(T), hipMemcpyHostToDevice));
    return dev;
}

struct Trial {
    const char* mode;
    void (*run)(const BfJobs&, int);
    std::vector<float> times;
};

template<int NC, int NT, int M, int U>
void submit(const BfJobs& jobs, int nj) {
    if constexpr (M == -2) {
        mv_launch<NC>(2, jobs, nj, 1280, true, nullptr);
    } else if constexpr (M < 0) {
        const dim3 grid(1280 / kWarps, nj);
        strata_ds4_launch(q8_mv_kernel<NC,true>, grid, kThreads, 0, nullptr, jobs);
    } else mi50_q8::launch<NC, NT, M, U>(jobs, nj, nullptr);
}

template<int NC>
void test(int nj, int rounds, int calls, std::mt19937& rng) {
    constexpr int k = 5120, ld = 5440, guard = 29;
    const int n = 1280 + (nj-1) * 512;
    std::vector<uint8_t> weights(n * ld);
    for (auto& i : weights) i = (uint8_t) rng();
    for (size_t i = 0; i < weights.size(); i += 34) {
        const uint16_t scale = (uint16_t) ((rng() & 0x8000u) | (1u + rng() % 0x6000u));
        std::memcpy(&weights[i], &scale, 2);
    }
    std::vector<int8_t> q(k * NC * nj);
    std::vector<float> d(q.size()/32), bias(n);
    for (auto& v : q) v = (int8_t) rng();
    for (auto& v : d) v = (1 + rng() % 1000) * 0.0000237f;
    for (auto& v : bias) v = (int32_t) rng() * 0x1p-22f;
    uint8_t* w = upload(weights);
    int8_t* xq = upload(q);
    float* xd = upload(d);
    float* b = upload(bias);
    // Leave room between jobs and columns, and before and after the output.
    const int capacity = (n + 2 * nj * guard) * NC + guard;
    std::vector<uint32_t> ref(capacity, 0xffffffffu), got(capacity);
    std::vector<bool> live(capacity, false);
    const size_t bytes = ref.size() * sizeof(uint32_t);
    float* y;
    check(hipMalloc(&y, bytes));
    BfJobs jobs{};
    int row = 0, offset = guard;
    for (int j = 0; j < nj; ++j) {
        BfJob& a = jobs.j[j];
        a.k = k; a.n = j ? 512 : 1280; a.ncol = NC; a.ld = ld;
        a.w = w + row * ld;
        a.xq = xq; a.xd = xd;
        a.y = y + offset; a.ycs = a.n + guard;
        a.alpha = 1.0f;
        for (int c = 0; c < NC; ++c)
            std::fill_n(live.begin()+offset+c*a.ycs, a.n, true);
        offset += NC * (a.n + 2 * guard);
        row += a.n;
    }
#define V(t,m,u) { #t "-" #m "-" #u, submit<NC, t, m, u>, {} }
#define SET(t,u) V(t,0,u), V(t,1,u), V(t,2,u), V(t,3,u), V(t,4,u), V(t,5,u), V(t,6,u), V(t,7,u)
    std::vector<Trial> cases = {
        {"reference", submit<NC, kThreads, -1, 1>, {}},
        SET(64,1), SET(128,1), SET(256,1), SET(128,2), SET(128,5), SET(256,5),
    };
#undef SET
#undef V
    for (int separate : {1,0}) {
        // First test independent input offsets, bias and output scale.
        // Then time the shared quantized input used by wq_a + wkv.
        for (int j = 0; j < nj; ++j) {
            BfJob& a = jobs.j[j];
            a.xq = xq + separate * j * NC * k; a.xd = xd + separate * j * NC * k / 32;
            a.bias = separate ? b + (j ? 1280 + (j-1)*512 : 0) : nullptr;
            a.alpha = separate ? (j-1.5f)*0.75f : 1.0f;
        }
        for (auto& t : cases) {
            check(hipMemset(y, 0xff, bytes));
            t.run(jobs, nj);
            check(hipGetLastError());
            check(hipMemcpy(got.data(), y, bytes, hipMemcpyDeviceToHost));
            if (&t == &cases[0]) {
                for (int i = 0; i < capacity; ++i) {
                    const bool bad = live[i] ? (got[i] & 0x7f800000u) == 0x7f800000u : got[i] != 0xffffffffu;
                    if (bad) { std::fprintf(stderr, "reference failed at %d\n",i); std::exit(2); }
                }
                ref = got;
            } else if (got != ref) {
                const size_t i = std::mismatch(got.begin(), got.end(), ref.begin()).first - got.begin();
                std::fprintf(stderr, "mismatch %s NC=%d nj=%d separate=%d i=%zu %08x vs %08x\n",
                             t.mode, NC, nj, separate, i, ref[i], got[i]);
                std::exit(3);
            }
        }
    }
    hipEvent_t start, stop;
    check(hipEventCreate(&start)); check(hipEventCreate(&stop));
    std::vector<size_t> order(cases.size());
    std::iota(order.begin(), order.end(), 0);
    for (int r = -1; r < rounds; ++r) {
        std::shuffle(order.begin(), order.end(), rng);
        for (auto j : order) {
            Trial& t = cases[j];
            check(hipEventRecord(start));
            for (int i = 0; i < calls; ++i) t.run(jobs, nj);
            check(hipEventRecord(stop));
            check(hipEventSynchronize(stop)); check(hipGetLastError());
            float ms = 0;
            check(hipEventElapsedTime(&ms, start, stop));
            if (r >= 0) t.times.push_back(ms * 1000 / calls);
        }
    }
    for (auto& t : cases) std::sort(t.times.begin(), t.times.end());
    const float ref_us = cases[0].times[rounds / 2];
    for (auto& t : cases) {
        const float us = t.times[rounds/2];
        std::printf("%d %d %4d %-12s %9.3f %9.3f %9.3f %+.2f%% exact=%d\n",
                    NC, nj, n, t.mode, us, t.times.front(), t.times.back(), 100*(us/ref_us-1), 2*n*NC);
    }
    std::fflush(stdout);
    check(hipEventDestroy(start)); check(hipEventDestroy(stop));
    check(hipFree(w)); check(hipFree(xq)); check(hipFree(xd)); check(hipFree(b)); check(hipFree(y));
}
}

int main(int argc, char** argv) {
    const int id = argc > 1 ? std::atoi(argv[1]) : 0;
    const int rounds = argc > 2 ? std::atoi(argv[2]) : 9;
    const int calls = argc > 3 ? std::atoi(argv[3]) : 48;
    if (id < 0 || rounds < 1 || !(rounds & 1) || calls < 1 || argc > 4) return 2;
    check(hipSetDevice(id));
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop,id));
    if (std::strncmp(prop.gcnArchName,"gfx906",6) || (prop.gcnArchName[6] && prop.gcnArchName[6] != ':') ||
        prop.warpSize != 64) return 2;
    std::mt19937 rng(1214);
    std::printf("%s GPU%d, %d samples x %d calls, timing in us\n",prop.gcnArchName,id,rounds,calls);
    std::puts("NC nj n threads-mode-unroll median min max delta");
    for (int nj : {2,3,4}) {
        test<1>(nj, rounds, calls, rng);
        test<2>(nj, rounds, calls, rng);
    }
}
"""


def measurements(path):
    """Reject partial sweeps, mismatched element counts or missing guards."""
    data = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 3 or not lines[0].startswith("gfx906") or not lines[1].startswith("NC nj n "):
        raise ValueError(f"{path}: missing HIP header")
    for line in lines[2:]:
        c, count, rows, mode, median, low, high, _, exact = line.split()
        nc, nj, n = int(c), int(count), int(rows)
        us = float(median)
        if nc not in (1, 2) or nj not in (2, 3, 4) or n != 1280 + (nj-1)*512 or exact != f"exact={2*n*nc}":
            raise ValueError(f"{path}: invalid shape or element count: {line}")
        if (nc, nj, mode) in data or not (0 < float(low) <= us <= float(high) < math.inf):
            raise ValueError(f"{path}: duplicate or invalid timing: {line}")
        data[nc, nj, mode] = us
    modes = {m for _, _, m in data}
    sweep = {f"{nt}-{m}-{u}" for nt, u in ((64,1),(128,1),(256,1),(128,2),(128,5),(256,5)) for m in range(8)}
    if modes not in (sweep | {"reference"}, {"reference", "selected"}) or len(data) != 6*len(modes):
        raise ValueError(f"{path}: incomplete sweep")
    return data


def report(paths):
    results = [measurements(p) for p in paths]
    if any(d.keys() != results[0].keys() for d in results):
        raise ValueError("use logs from the same probe")
    modes = {m for _, _, m in results[0]} - {"reference"}
    for nc in (1, 2):
        def rank(mode):
            deltas = [d[nc, nj, mode] / d[nc, nj, "reference"] - 1 for d in results for nj in (2, 3, 4)]
            return max(deltas), sum(deltas)/len(deltas), mode
        ranked = sorted(map(rank, modes))
        print(f"NC={nc} ranked by worst delta over all devices and job counts")
        for worst, mean, mode in ranked[:5]:
            print(f"{mode:12} worst={worst:+.2%} mean={mean:+.2%}")
        worst, _, mode = ranked[0]
        if worst >= 0:
            print("No candidate improves every case")
        for path, data in zip(paths, results):
            for nj in (2, 3, 4):
                ref, trial = data[nc, nj, "reference"], data[nc, nj, mode]
                print(f"{path.name} nj={nj} {mode} {ref:.3f} -> {trial:.3f} us {trial/ref-1:+.2%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--emit", type=Path)
    action.add_argument("--report", nargs="+", type=Path, metavar="LOG")
    ap.add_argument("--selected", action="store_true", help="time the actual device and shape dispatch")
    args = ap.parse_args()
    if args.report:
        report(args.report)
    else:
        args.emit.write_text(source(args.root / "engine", args.selected), encoding="utf-8")
