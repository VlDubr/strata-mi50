#!/usr/bin/env python3
"""Replay the MI50 Q8_0 row kernels and production dispatcher on the host.

CXX=clang++ UBSAN=1 python3 -B tools/mi50_q8_proj_check.py
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

if __package__:
    from . import mi50_gemv12_check, mi50_q8_proj, test_mi50_gpu11
else:
    import mi50_gemv12_check
    import mi50_q8_proj
    import test_mi50_gpu11

ENGINE = Path(__file__).resolve().parents[1] / "engine"


def harness():
    src = mi50_q8_proj.source(ENGINE, selected=True)
    sim = test_mi50_gpu11.PRELUDE.split("static int epoch;")[0]
    sim = sim.replace("Index blockIdx, threadIdx, blockDim;", "thread_local Index blockIdx, threadIdx, blockDim;")
    sim = sim.replace("grid.y == 17", "grid.y == expect_y && grid.x == expect_x / (nt / 32)")
    sim = sim.replace("int expected_grid;", "int expected_grid, expect_x, expect_y;")
    device = mi50_gemv12_check.PRELUDE.split("struct int2")[0]
    kernels = src[src.index("namespace x3 {"):src.index("void check(hipError_t err)")]
    return sim + device + PRELUDE + kernels + TEST


PRELUDE = r"""
#include <barrier>
#include <thread>
#include <algorithm>
#include <limits>
using std::min;
// These tests supply raw Q8_0. Dispatching the packed fallback is a failure.
template<class A>
void strata_ds4_launch(void (*)(A, unsigned), dim3, int, int, cudaStream_t, const A&, unsigned) {
    assert(false);
}
std::barrier<> step(32);
float shfl[32];
void __syncwarp() { step.arrive_and_wait(); }
float __shfl_xor_sync(unsigned, float v, int delta) {
    const int lane = threadIdx.x & 31;
    shfl[lane] = v;
    __syncwarp();
    const float r = shfl[lane ^ delta];
    __syncwarp();
    return r;
}
uint32_t __funnelshift_r(uint32_t lo, uint32_t hi, unsigned sh) {
    return (uint32_t) ((((uint64_t) hi << 32) | lo) >> sh);
}
"""


TEST = r"""
void guard(int flags) {
    probing = true;
    alignas(16) uint8_t tmp[64]{};
    for (int nj : {2,3,4}) for (int nc : {1,2}) {
        BfJobs jobs{};
        for (int j = 0; j < nj; ++j) {
            BfJob& a = jobs.j[j];
            a.k = 5120; a.n = j ? 512 : 1280; a.ld = 5440; a.ncol = nc;
            a.w = tmp; a.y = (float*)tmp; a.xq = (int8_t*)tmp; a.xd = (float*)tmp;
        }
        auto probe = [&](const BfJobs& x, int n, int count, bool vec, bool fast) {
            selected = nullptr;
            expect_y = fast ? 1 : count;
            expect_x = fast ? 1280 + (count - 1)*512 : ((n + 7)/8)*8;
            if (nc == 1) mv_launch<1>(2, x, count, n, vec, nullptr);
            else mv_launch<2>(2, x, count, n, vec, nullptr);
            const Kernel fallback = nc == 1 ? reinterpret_cast<Kernel>(vec ? q8_mv_kernel<1,true> : q8_mv_kernel<1,false>)
                                            : reinterpret_cast<Kernel>(vec ? q8_mv_kernel<2,true> : q8_mv_kernel<2,false>);
            assert(selected && ((selected != fallback) == fast));
        };
        for (int d : {0,1,2,3,4,5,-1,0}) {
            device = d;
            probe(jobs, 1280, nj, true, (d == 0 || d == 2) && (flags & nc));
        }
        probe(jobs, 1280, nj, false, false);
        probe(jobs, 1281, nj, true, false);
        probe(jobs, 1280, 1, true, false);
        probe(jobs, 1280, 5, true, false);
        assert(!mi50_q8::eligible(jobs,nj,1280,4));
#define BAD(expr) do { BfJobs x = jobs; auto& v = x.j[nj-1]; expr; probe(x,1280,nj,true,false); } while (false)
        BAD(v.w = tmp+4); BAD(++v.xq); BAD(++v.ld); BAD(++v.k); BAD(--v.n);
        BAD(v.ncol = 3-nc); BAD(v.w = nullptr); BAD(v.xd = nullptr); BAD(v.y = nullptr);
        BAD(v.xq = nullptr); BAD(std::swap(x.j[0],x.j[1]));
#undef BAD
    }
}

// One logical warp with real barriers runs every lane of a selected row.
// Include the first and last block of each job and disjoint activations.
template<int NC>
void replay(std::mt19937& rng) {
    constexpr int n = 2816, ld = 5440, k = 5120, pad = 13;
    std::vector<uint8_t> weights(n*ld);
    for (auto& i : weights) i = (uint8_t) rng();
    for (int i = 0; i < n*ld; i += 34) {
        const uint16_t scale = (uint16_t) ((rng() & 0x8000u) | (1u + rng() % 0x6000u));
        std::memcpy(&weights[i], &scale, 2);
    }
    std::vector<int8_t> q(4 * k * NC);
    std::vector<float> d(q.size()/32), bias(n);
    for (auto& i : q) i = (int8_t) rng();
    for (auto& i : d) i = (1 + rng() % 1000) * 0.0000237f;
    for (auto& i : bias) i = (int32_t) rng() * 0x1p-22f;
    constexpr int ycs = n + 2 * pad;
    std::vector<float> ref(ycs*NC, 1e30f), got(ref.size(), 1e30f);
    BfJobs jobs{}, old{};
    int base = 0;
    for (int j = 0; j < 4; ++j) {
        BfJob& a = jobs.j[j];
        a.k = k; a.ld = ld; a.n = j ? 512 : 1280; a.ncol = NC;
        a.w = weights.data() + base*ld;
        a.xq = q.data() + j*k*NC;
        a.xd = d.data() + j*k*NC/32;
        a.y = got.data() + pad + base; a.ycs = ycs;
        a.bias = j%2 ? bias.data() + base : nullptr;
        a.alpha = (j-1.5f)*0.75f;
        old.j[j] = a;
        old.j[j].y = ref.data() + pad + base;
        base += a.n;
    }
    std::vector<std::thread> warp;
    for (int lane = 0; lane < 32; ++lane) warp.emplace_back([&,lane] {
        int base = 0;
        for (int j = 0; j < 4; ++j) {
            for (int r : {0, jobs.j[j].n-1}) {
                blockDim.x = kThreads;
                blockIdx.y = j;
                blockIdx.x = r / 8;
                threadIdx.x = lane + (r % 8) * 32;
                q8_mv_kernel<NC,true>(old);
                __syncwarp();
                blockIdx.y = 0;
#define TRY(nt,mode,u) do { \
    blockDim.x = nt; blockIdx.x = (base+r)/(nt/32); threadIdx.x = lane + (base+r)%(nt/32)*32; \
    mi50_q8::projection<NC,nt,mode,u>(jobs); \
    if (lane == 0) for (int c = 0; c < NC; ++c) { \
        const int i = pad + base + r + c*ycs; \
        assert(std::isfinite(ref[i]) && ref[i] != 1e30f && !std::memcmp(&ref[i],&got[i],4)); \
        got[i] = 1e30f; \
    } \
    __syncwarp(); \
} while (false)
                TRY(64,0,1); TRY(128,1,2); TRY(256,2,5); TRY(64,3,1);
                TRY(128,4,1); TRY(256,5,5); TRY(64,6,1); TRY(128,7,2);
#undef TRY
            }
            base += jobs.j[j].n;
        }
    });
    for (auto& t : warp) t.join();
    for (float v : got) assert(v == 1e30f);
}

int main(int argc, char** argv) {
    if (argc > 1) { guard(std::atoi(argv[1])); return 0; }
    std::mt19937 rng(1214);
    replay<1>(rng);
    replay<2>(rng);
}
"""


class Projection(unittest.TestCase):
    def test_guard_counts(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "probe.log"
            lines = ["gfx906 GPU0", "NC nj n threads-mode-unroll median min max delta"]
            for nc in (1, 2):
                for nj in (2, 3, 4):
                    n = 1280 + (nj-1) * 512
                    for mode in ("selected", "reference"):
                        lines.append(f"{nc} {nj} {n} {mode} 1 1 2 +0% exact={2*n*nc}")
            text = "\n".join(lines)
            path.write_text(text, encoding="utf-8")
            self.assertEqual(len(mi50_q8_proj.measurements(path)), 12)
            for bad in (text.replace("exact=3584", "exact=35", 1), "\n".join(lines[:-1]), text+"\n"+lines[-1]):
                path.write_text(bad, encoding="utf-8")
                with self.assertRaises(ValueError):
                    mi50_q8_proj.measurements(path)

    def test_wave_replay(self):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "projection"
            flags = ["-fsanitize=undefined", "-fno-sanitize-recover=all"] if os.environ.get("UBSAN") else []
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-pthread", "-O1", "-fno-strict-aliasing",
                            "-ffp-contract=off", *flags, "-I", ENGINE / "include", "-x", "c++", "-", "-o", str(exe)],
                           input=harness(), text=True, check=True)
            subprocess.run([exe], check=True, timeout=60)
            for flag in (None, "0", "1", "2", "3", "4", "11", "x", ""):
                env = dict(os.environ)
                env.pop("DS4_MI50_Q8_PROJ", None)
                if flag is not None:
                    env["DS4_MI50_Q8_PROJ"] = flag
                subprocess.run([exe, flag if flag in ("1", "2", "3") else "0"], env=env, check=True)


if __name__ == "__main__":
    unittest.main()
