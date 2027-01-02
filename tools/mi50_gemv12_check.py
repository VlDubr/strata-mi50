#!/usr/bin/env python3
"""Replay 1214 GEMV candidates against the engine in a simulated wave64.

Run with CXX=clang++ UBSAN=1 python3 -B tools/mi50_gemv12_check.py
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

if __package__:
    from . import mi50_gemv12, test_mi50_gpu11
else:
    import mi50_gemv12
    import test_mi50_gpu11

ENGINE = Path(__file__).resolve().parents[1] / "engine"


def harness():
    src = mi50_gemv12.source(ENGINE)
    sim = test_mi50_gpu11.PRELUDE
    sim = sim.replace("grid.y == 17", "grid.y == expected_jobs && grid.x == expected_grid && nt == blockDim.x")
    sim = sim.replace("int expected_grid;", "int expected_grid, expected_jobs;")
    kernels = src[src.index("constexpr int kQ5_K ="):src.index("void check(hipError_t err)")]
    kernels += (ENGINE / "src/dsv41_mi50/ds4_sub8_hip.inc").read_text(encoding="utf-8")
    gemv13 = (ENGINE / "src/dsv41_mi50/ds4_gemv13.inc").read_text(encoding="utf-8")
    # Serial replay has no barrier. Refill each wo_b tile before a lane
    # reads it. The standalone HIP probe checks actual wave coordination.
    kernels += gemv13.replace("if (tid < tile) {", "for (int tid = 0; tid < tile; ++tid) {")
    kernels = kernels.replace("#if defined(__gfx906__)", "#if 1")
    # Exercise the actual dispatch, including the unmodified generic path.
    cu = (ENGINE / "src/dsv41_mi50/ds4_iq.cu").read_text(encoding="utf-8")
    a = cu.index("template <int T>\nvoid mv_nc(")
    selector = cu[a:cu.index("\n}", a) + 2]
    return sim + PRELUDE + kernels + selector + TEST


PRELUDE = r"""

#define STRATA_USE_HIP 1
#define STRATA_EXPERIMENTAL_GFX906 1
// Simulated GPU selection across valid, incompatible and failed queries.
int device;
constexpr int cudaSuccess = 0;
struct cudaDeviceProp { const char* gcnArchName; int warpSize; };
int cudaGetDevice(int* d) { *d = device; return device < 0; }
int cudaGetDeviceProperties(cudaDeviceProp* p, int d) {
    const char* names[] = {"gfx906", "gfx90a", "gfx906:sramecc+:xnack-", "gfx9060", "gfx906"};
    if (d >= 5) return 1;
    p->warpSize = d == 4 ? 32 : 64;
    p->gcnArchName = names[d];
    return 0;
}
struct int2 { int x,y; };
int2 make_int2(int x, int y) { return {x,y}; }
uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x,y,z,w}; }
// Unused by Q5_K, required only to parse the other template branches.
float __uint_as_float(unsigned) { std::abort(); }
int __vsub4(int, int) { std::abort(); }
int __byte_perm(int, int, int) { std::abort(); }
"""


TEST = r"""
template<int NC, int NT, int M, int K = 0, int Lanes = 0>
void simulate(Jobs jobs, float* out) {
    blockDim.x = NT;
    blockIdx.y = 1;
    MvJob& a = jobs.j[1];
    a.y = out;
    constexpr int rows = NT / (Lanes ? Lanes : M <= -2 ? 8 : 32);
    for (blockIdx.x = 0; blockIdx.x * rows < a.n; ++blockIdx.x)
        for (int step = 0; step < 8; ++step) {
            ++epoch;
            for (threadIdx.x = 0; threadIdx.x < NT; ++threadIdx.x) {
                if constexpr (M == -4) mi50_gemv13::wo_b(jobs);
                else if constexpr (Lanes) mi50_gemv13::q5<NC, K, NT, Lanes, M, 1>(jobs);
                else if constexpr (M == -5) mi50_sub8::q5<NC, K, NT, true, true>(jobs);
                else if constexpr (M <= -2) mi50_sub8::q5<NC, K, NT, M == -2>(jobs);
                else if constexpr (M < 0) mv_kernel<kQ5_K, NC>(jobs);
                else mi50_gemv::q5<NC, NT, M, K>(jobs);
            }
        }
}

template<int K, int NC>
void test(std::mt19937& rng) {
    constexpr int n = 17, stride = K / 256 * 176;
    constexpr int guard = 9, ycs = n + 3;
    std::vector<uint8_t> w(n * stride);
    for (auto& i : w) i = (uint8_t) rng();
    for (size_t i = 0; i < w.size(); i += 176) {
        uint16_t scale[2] = {(uint16_t) (0x0800u + rng()%0x3000u), (uint16_t) (0x0800u + rng()%0x3000u)};
        std::memcpy(&w[i], scale, 4);
    }
    std::vector<int8_t> q(K * NC);
    std::vector<int16_t> xs(q.size()/16);
    std::vector<float> d(q.size()/32), bias(n);
    for (auto& x : q) x = (int8_t) rng();
    for (int i = 0; i < (int) xs.size(); ++i)
        for (int k = 0; k < 16; ++k) xs[i] += q[16*i + k];
    for (auto& x : d) x = (1 + rng()%1000) * 0.000317f;
    for (auto& x : bias) x = (int32_t) rng() * 0x1p-22f;
    Jobs j{};
    MvJob& a = j.j[1];
    a.type = kQ5_K; a.k = K; a.n = n; a.ncol = NC; a.ld = stride;
    a.w = w.data(); a.xq = q.data(); a.xd = d.data(); a.xs = xs.data(); a.ycs = ycs;
    constexpr float empty = 1e30f;
    std::vector<float> ref(ycs * NC + 2 * guard, empty), got(ref.size());
    a.bias = NC > 1 ? bias.data() : nullptr;
    a.alpha = NC > 1 ? -0.75f : 1.0f;
    simulate<NC, kThreads, -1>(j, ref.data()+guard);
    for (int i = 0; i < (int) ref.size(); ++i) {
        const int row = i - guard;
        const bool active = row >= 0 && row < ycs * NC && row%ycs < n;
        assert(std::isfinite(ref[i]) && (ref[i] != empty) == active);
    }
#define TRY(nt,mask,...) do { \
    std::fill(got.begin(), got.end(), empty); \
    simulate<NC, nt, mask, __VA_ARGS__>(j, got.data()+guard); \
    assert(std::memcmp(got.data(), ref.data(), got.size()*sizeof(float)) == 0); \
} while (false)
    TRY(64,0,0); TRY(128,0,0); TRY(256,0,0); TRY(512,0,0);
    TRY(128,1,0); TRY(128,2,0); TRY(128,3,0); TRY(128,4,0);
    TRY(128,5,0); TRY(128,6,0); TRY(128,7,0);
    TRY(64,7,0); TRY(256,7,0); TRY(512,7,0); TRY(256,3,0);
    TRY(128,0,K); TRY(128,3,K); TRY(128,7,K);
    TRY(64,8,0); TRY(128,8,0); TRY(256,8,0); TRY(512,8,0);
    TRY(128,9,0); TRY(128,10,0); TRY(128,11,0); TRY(128,12,0);
    TRY(128,13,0); TRY(128,14,0); TRY(128,15,0);
    TRY(128,24,0); TRY(128,25,0); TRY(128,26,0); TRY(128,27,0); TRY(128,31,0);
    TRY(128,8,K); TRY(128,11,K); TRY(128,15,K); TRY(128,24,K); TRY(128,27,K); TRY(128,31,K);
    if constexpr (K == 1280 || K == 2304) {
        if constexpr (K == 1280 && NC == 1) TRY(64,-5,K);
        TRY(64,-2,K); TRY(128,-2,K); TRY(128,-3,K);
    } else if constexpr (K == 4096) TRY(768,NC == 1 ? 31 : 3,K,32);
    else if constexpr (K == 5120) TRY(NC == 1 ? 256 : 512,NC == 1 ? 15 : 3,K,32);
    else if constexpr (NC == 1) TRY(256,-4,K,32);
    else TRY(768,3,K,32);
#undef TRY
}

template<int K>
Kernel expected_sub8(int nc) {
    return nc == 1 ? reinterpret_cast<Kernel>(mi50_sub8::q5<1,K,64,true>)
                   : reinterpret_cast<Kernel>(mi50_sub8::q5<2,K,128,true>);
}

template<int NC>
Kernel expected_gemv13(int k) {
    using namespace mi50_gemv13;
    if (k == 4096) return reinterpret_cast<Kernel>(q5<NC,4096,768,32,NC == 1 ? 31 : 3,1>);
    if (k == 5120) return reinterpret_cast<Kernel>(q5<NC,5120,NC == 1 ? 256 : 512,32,NC == 1 ? 15 : 3,1>);
    assert(k == 8192);
    if constexpr (NC == 1) return reinterpret_cast<Kernel>(wo_b);
    return reinterpret_cast<Kernel>(q5<2,8192,768,32,3,1>);
}

void test_guard(int flags, int sub8, bool gemv13) {
    assert(mi50_sub8::mode() == sub8);
    assert(mi50_sub8::enabled() == (sub8 != 0));
    assert(mi50_gemv13::enabled() == gemv13);
    for (int d : {0, 1, 2, 3, 4, 5, -1, 0}) {
        device = d;
        for (int nc : {0, 1, 2, 3, 4, 8})
            assert(mi50_gemv::enabled(nc) ==
                   ((d == 0 || d == 2) && (nc == 1 || nc == 2) && (flags & nc)));
    }
    alignas(16) uint8_t test[64] = {};
    struct Shape { int k, n, nj; };
    for (auto shape : {Shape{1280,32768,1}, Shape{4096,1024,8}, Shape{8192,5120,1},
                       Shape{5120,2304,2}, Shape{2304,5120,1}, Shape{5120,129280,1}}) {
        for (int nc : {1, 2}) {
            const int k = shape.k, n = shape.n, nj = shape.nj;
            Jobs jobs{};
            for (int j = 0; j < nj; ++j) {
                MvJob& v = jobs.j[j];
                v.k = k; v.n = n; v.type = kQ5_K; v.ncol = nc; v.ld = k / 256 * 176;
                v.w = test; v.xq = (int8_t*) test; v.xd = (float*) test;
                v.xs = (int16_t*) test; v.y = (float*) test;
            }
            assert(mi50_gemv::eligible(jobs,nj,n,nc));
            probing = true;
            selected = nullptr;
            blockDim.x = k == 8192 && nc == 1 ? 64 : 128;
            expected_grid = n / (blockDim.x / 32);
            expected_jobs = nj;
            assert(nc == 1 ? mi50_gemv::dispatch<1>(jobs,nj,n,nullptr)
                           : mi50_gemv::dispatch<2>(jobs,nj,n,nullptr));
            assert(selected);
            const auto chosen = selected;
            const auto generic = nc == 1 ? reinterpret_cast<Kernel>(mv_kernel<kQ5_K,1>)
                                         : reinterpret_cast<Kernel>(mv_kernel<kQ5_K,2>);
            auto verify = [&](const Jobs& x, bool fast) {
                selected = nullptr;
                const bool use8 = fast && sub8 && (k == 1280 || k == 2304);
                const bool use13 = fast && gemv13 && (k == 4096 || k == 5120 || k == 8192);
                blockDim.x = fast ? ((use8 || k == 8192) && nc == 1 ? 64 : 128) : kThreads;
                if (use13) blockDim.x = k == 5120 ? (nc == 1 ? 256 : 512) : k == 8192 && nc == 1 ? 256 : 768;
                const int lanes = use8 ? 8 : 32;
                expected_grid = (n + blockDim.x / lanes - 1) / (blockDim.x / lanes);
                mv_nc<kQ5_K>(x,nj,n,nc,nullptr);
                Kernel expected = fast ? chosen : generic;
                if (use8) expected = k == 1280 ? expected_sub8<1280>(nc) : expected_sub8<2304>(nc);
                if (use8 && sub8 == 2 && k == 1280 && nc == 1)
                    expected = reinterpret_cast<Kernel>(mi50_sub8::q5<1,1280,64,true,true>);
                if (use13) expected = nc == 1 ? expected_gemv13<1>(k) : expected_gemv13<2>(k);
                assert(selected == expected);
            };
            verify(jobs,flags & nc);
            for (int d : {1, 2, 3, 4, 5, -1}) {
                device = d;
                verify(jobs,d == 2 && (flags & nc));
            }
            device = 0;
            assert(!mi50_gemv::eligible(jobs,0,n,nc));
            assert(!mi50_gemv::eligible(jobs,nj,n-1,nc));
            assert(!mi50_gemv::eligible(jobs,nj,n,3));
#define BAD(expr) do { Jobs x = jobs; auto& v = x.j[nj-1]; expr; \
    assert(!mi50_gemv::eligible(x,nj,n,nc)); verify(x,false); } while(false)
            BAD(v.type = kQ4_K); BAD(v.ncol = 3-nc); BAD(v.xs = nullptr);
            BAD(++v.ld); BAD(++v.w); BAD(++v.xq); BAD(++v.k); BAD(--v.n);
            BAD(v.w = nullptr); BAD(v.xd = nullptr); BAD(v.y = nullptr);
#undef BAD
            probing = false;
        }
    }
}
int main(int argc, char** argv) {
    if (argc > 1) {
        assert(argc == 4);
        test_guard(std::atoi(argv[1]), std::atoi(argv[2]), std::atoi(argv[3]));
        return 0;
    }
    std::mt19937 rng(1214);
#define ONE(k) test<k,1>(rng); test<k,2>(rng)
    ONE(1280); ONE(4096); ONE(8192); ONE(5120); ONE(2304);
#undef ONE
}
"""


class Gemv(unittest.TestCase):
    def test_wave_replay(self):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "gemv12"
            flags = ["-fsanitize=undefined", "-fno-sanitize-recover=all"] if os.environ.get("UBSAN") else []
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O1", "-fno-strict-aliasing",
                            "-ffp-contract=off", *flags, "-I", ENGINE / "include", "-x", "c++", "-", "-o", str(exe)],
                           input=harness(), text=True, check=True)
            subprocess.run([exe], check=True, timeout=60)
            for flag in (None, "0", "1", "2", "3", "4", "11", "x", ""):
                switches = (None, "0", "1", "2", "11", "x", "")
                for sub8, gemv13 in [(s, None) for s in switches] + [(t, s) for t in ("1", "2") for s in switches[1:]] + [(None, "1")]:
                    with self.subTest(gemv=flag, sub8=sub8, gemv13=gemv13):
                        env = dict(os.environ)
                        for name, value in (("DS4_MI50_GEMV", flag), ("DS4_MI50_SUB8", sub8),
                                            ("DS4_MI50_GEMV13", gemv13)):
                            if value is None:
                                env.pop(name, None)
                            else:
                                env[name] = value
                        expected = flag if flag in ("1", "2", "3") else "0"
                        subprocess.run([exe, expected, sub8 if sub8 in ("1", "2") else "0", str(int(gemv13 == "1"))],
                                       env=env, check=True)


if __name__ == "__main__":
    unittest.main()
