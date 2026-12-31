#!/usr/bin/env python3
"""Compare gfx906 1214 expert decode kernels against the deployed MI50 path.

python3 tools/mi50_gpu11_tune.py --root . --device 1 --samples 7 --launches 48
python3 tools/mi50_gpu11_tune.py --root . --device 1 --quad

All kernels read the same synthetic packed weights and Q8 inputs. The
grouped cases include one or three repeated experts in two requests.
These timings cover only the requested projection, not full decode.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


def part(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


def variants(inc):
    """Reuse the exact reference load, unpack and reduction operations."""
    gate = part(inc, "template <int T, int NE>\n__global__", "__device__ __forceinline__ int sibling")
    down = part(inc, "template <int NE>\n__global__", "}  // namespace mi50_iq")
    gate = gate.replace("int NE>", "int NE, int NT, int Unroll, bool Barrier>")
    down = down.replace("int NE>", "int NE, int NT, int Unroll, bool Barrier>")
    gate = gate.replace(" gate(", " tune_gate(").replace("if (threadIdx.x < 128) {",
                        "for (int si = threadIdx.x; si < 128; si += NT) {")
    gate = gate.replace("ksigns8(threadIdx.x)", "ksigns8(si)").replace("signs[threadIdx.x]", "signs[si]")
    down = down.replace(" down(", " tune_down(")
    kernels = (gate + down).replace("kThreads", "NT").replace("kRows", "(NT / 32)")
    kernels = kernels.replace("#pragma unroll 1", "#pragma unroll Unroll")
    kernels = kernels.replace("__builtin_amdgcn_sched_barrier(0);", "if constexpr (Barrier) __builtin_amdgcn_sched_barrier(0);")
    return "namespace mi50_iq {\n" + kernels + WAVE + "\n}"


def source(engine, quad=False):
    folder = engine / "src/dsv41_mi50"
    cu = (folder / "ds4_iq.cu").read_text(encoding="utf-8")
    header = (folder / "ds4_iq.cuh").read_text(encoding="utf-8")
    inc = (folder / "ds4_iq_hip_mi50.inc").read_text(encoding="utf-8")
    return "\n".join((
        cu.splitlines()[0], cu.splitlines()[1], PRELUDE,
        part(header, "constexpr int kQ5_K =", "/// The trellis types"),
        part(header, "struct Args {", "/// grid (n_ff"),
        part(cu, "constexpr int kWarps =", "// 4 grid bytes"),
        part(cu, "struct Sub {", "// (b: the block"),
        part(cu, "template <int T>\n__device__ __forceinline__ float sub_dot(", "// values [8 p"),
        part(cu, "__device__ __forceinline__ float swiglu(", "// ---"),
        inc, variants(inc), QUAD if quad else "", "#define QUAD_ONLY " + str(int(quad)), RUNNER,
    ))


PRELUDE = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
namespace {
"""


WAVE = r"""
// Logical warps compute full 32-lane reductions for gate and up in
// opposite halves of the same wave. The only cross-half read
// is the completed up value for the final SwiGLU in lane zero.
template<int T, int NE, int NT, int Unroll, bool Barrier>
__global__ void __launch_bounds__(NT) wave_gate(const Args a) {
    const uint8_t* blob;
    int m0, m1;
    if (!group(a, blockIdx.y, blob, m0, m1)) return;
    __shared__ __align__(16) uint32_t tab[Ty<T>::TAB];
    __shared__ uint2 signs[128];
    load_tab<T>(tab);
    for (int si = threadIdx.x; si < 128; si += NT) {
        const uint32_t bits = ksigns8(si);
        signs[si] = make_uint2(byte_mask(bits), byte_mask(bits >> 4));
    }
    __syncthreads();
    const int row = blockIdx.x * (NT / 64) + (threadIdx.x >> 6);
    const int lane = threadIdx.x & 31, ib = lane & 7;
    const size_t role = (threadIdx.x & 32) ? a.tr[1] : a.tr[0];
    Weight* w = (Weight*) blob + role + (size_t) row * row_bytes_t<T>(kDim);
    for (int m = m0; m < m1; m += NE) {
        int e[NE];
        float acc[NE] = {};
#pragma unroll
        for (int i = 0; i < NE; ++i)
            e[i] = m + i < m1 && a.grp_ptr ? a.grp_ent[m + i] : m + i;
#pragma unroll Unroll
        for (int j = 0; j < kDim / (32 * 32); ++j) {
            const int blk = (lane >> 3) + 4 * j, kb = lane + 32 * j;
            Weight* b = w + blk * Ty<T>::B;
            const uint2 q = weight2<uint2>(b + 2 + 8 * ib);
            const uint16_t d = weight2<uint16_t>(b);
            const int sc = T == kIQ2_XS ? b[66 + ib] : 0;
            int4 lo[NE], hi[NE];
            float dx[NE];
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                if (m + i >= m1) continue;
                const int xr = a.grp_ptr ? e[i] >> 3 : 0;
                const int p = xr * (kDim / 32) + kb;
                const int4* x = (const int4*) (a.xq + p * 32);
                lo[i] = x[0];
                hi[i] = x[1];
                dx[i] = a.xd[p];
            }
#if defined(__gfx906__) && __has_builtin(__builtin_amdgcn_sched_barrier)
            if constexpr (Barrier) __builtin_amdgcn_sched_barrier(0);
#endif
            Sub s;
            unpack_iq2<T>(q, d, sc, (const uint2*) tab, signs, s);
#pragma unroll
            for (int i = 0; i < NE; ++i)
                if (m + i < m1) acc[i] = fmaf(dx[i], sub_dot<T>(s, lo[i], hi[i]), acc[i]);
        }
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            if (m + i >= m1) continue;
            const float v = reduce_gate(acc[i]);
            const float up = __shfl_xor_sync(0xffffffffu, v, 32, 64);
            if (!(threadIdx.x & 63)) a.h[e[i] * kFf + row] = swiglu(v, up, a.limit);
        }
    }
}
"""


RUNNER = r"""
void check(hipError_t err) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(err));
        std::exit(1);
    }
}
template<class T> T* upload(const std::vector<T>& v) {
    T* p;
    check(hipMalloc(&p, v.size() * sizeof(T)));
    check(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    return p;
}
using namespace mi50_iq;
template<int T, int NE>
void reference(Args a, int n) {
    if constexpr (T == kQ3_K)
        down<NE><<<dim3(kDim / kRows, n), kThreads>>>(a);
    else
        gate<T, NE><<<dim3(kFf / kRows, n), kThreads>>>(a);
}

template<int T, int NE, int NT, int U, bool B, bool Wave>
void tuned(Args a, int n) {
    static_assert(NT % 64 == 0 && kDim % (NT / 32) == 0 && kFf % (NT / 32) == 0);
    if constexpr (T == kQ3_K) {
#if QUAD_ONLY
        quad_down<NE, NT, U, B><<<dim3(kDim / (NT / 32), n), NT>>>(a);
#else
        tune_down<NE, NT, U, B><<<dim3(kDim / (NT / 32), n), NT>>>(a);
#endif
    } else if constexpr (Wave)
        wave_gate<T, NE, NT, U, B><<<dim3(kFf / (NT / 64), n), NT>>>(a);
    else
        tune_gate<T, NE, NT, U, B><<<dim3(kFf / (NT / 32), n), NT>>>(a);
}

struct Trial {
    const char* name;
    void (*run)(Args, int);
    std::vector<float> us;
};
template<int T, int NE>
void screen(const char* type, int samples, int launches, int paired, Args a, std::mt19937& rng) {
    static_assert(NE == 1 || NE == 2);
    const int n = NE == 1 ? 5 : 10 - paired;
    std::vector<int> start{0}, entries;
    for (int i = 0; i < n; ++i) {
        if (i < 5) entries.push_back(3 + i);
        if (i < paired || i >= 5) entries.push_back(11 + (i < paired ? i : paired + i - 5));
        start.push_back((int) entries.size());
    }
    int* offs = upload(start);
    int* ent = upload(entries);
    int* count = upload(std::vector<int>{n});
    if constexpr (NE == 2) {
        a.grp_ptr = a.plan_ptr;
        a.plan_ptr = nullptr;
        a.grp_start = offs; a.grp_ent = ent; a.n_groups = count;
    }
#if QUAD_ONLY
#define ROW_LABEL "quad-"
#else
#define ROW_LABEL "row-"
#endif
#define V(t,u,b) { ROW_LABEL #t "-" #u "-" #b, tuned<T, NE, t, u, b, false>, {} }
#define W(t,u,b) { "wave-" #t "-" #u "-" #b, tuned<T, NE, t, u, b, true>, {} }
    std::vector<Trial> cases = {
        {"reference", reference<T, NE>, {}},
        V(64,1,1), V(128,1,1), V(512,1,1),
        V(64,1,0), V(128,1,0), V(256,1,0), V(512,1,0),
#if QUAD_ONLY
        V(256,1,1),
#endif
    };
    if constexpr (NE == 2) cases.push_back({"reuse-1", reference<T, 1>, {}});
    if constexpr (T != kQ3_K) {
        cases.insert(cases.end(), {
            // The gate loop has exactly five steps. The Q3_K loop varies
            // by lane, so it only tests the non-unrolled bodies.
            V(128,5,0), V(256,5,0), V(128,5,1), V(256,5,1),
            W(64,1,1), W(128,1,1), W(256,1,1), W(512,1,1),
            W(64,1,0), W(128,1,0), W(256,1,0), W(512,1,0),
            W(128,5,0), W(256,5,0), W(128,5,1), W(256,5,1),
        });
    }
#undef ROW_LABEL
#undef V
#undef W
    constexpr size_t cols = T == kQ3_K ? kDim : kFf, pad = 32;
    std::vector<uint32_t> ref(16 * cols + 2 * pad, 0xffffffffu), got(ref.size());
    const size_t size = ref.size() * sizeof(uint32_t);
    float* buf;
    check(hipMalloc(&buf, size));
    a.h = a.part = buf + pad;
    for (auto& c : cases) {
        check(hipMemset(buf, 0xff, size));
        // Two additional empty groups exercise the n_groups check.
        c.run(a, n + (NE == 2 ? 2 : 0));
        check(hipGetLastError());
        check(hipMemcpy(got.data(), buf, size, hipMemcpyDeviceToHost));
        if (&c == &cases.front()) {
            for (int row = 0; row < 16; ++row) {
                if (!(NE == 1 ? row < n : row % 8 >= 3)) continue;
                for (int j = 0; j < (int) cols; ++j) {
                    const size_t i = pad + row * cols + j;
                    if ((got[i] & 0x7f800000u) == 0x7f800000u) {
                        std::fprintf(stderr, "reference invalid at %zu\n", i);
                        std::exit(1);
                    }
                    ref[i] = got[i];
                }
            }
        }
        const auto bad = std::mismatch(got.begin(), got.end(), ref.begin());
        if (bad.first != got.end()) {
            std::fprintf(stderr, "%s NE=%d %s mismatch at %td, %08x vs %08x\n", type, NE, c.name,
                         bad.first - got.begin() - (std::ptrdiff_t) pad, *bad.first, *bad.second);
            std::exit(1);
        }
    }
    hipEvent_t t0, t1;
    check(hipEventCreate(&t0));
    check(hipEventCreate(&t1));
    std::vector<Trial*> order;
    for (auto& c : cases) order.push_back(&c);
    for (int r = -1; r < samples; ++r) {
        std::shuffle(order.begin(), order.end(), rng);
        for (Trial* c : order) {
            check(hipEventRecord(t0, nullptr));
            for (int j = 0; j < launches; ++j) c->run(a, n);
            check(hipEventRecord(t1, nullptr));
            check(hipEventSynchronize(t1));
            check(hipGetLastError());
            float ms = 0;
            check(hipEventElapsedTime(&ms, t0, t1));
            if (r >= 0) c->us.push_back(ms * 1000.f / launches);
        }
    }
    for (auto& c : cases) std::sort(c.us.begin(), c.us.end());
    const auto median = [&](const Trial* c) { return c->us[samples / 2]; };
    const float base = median(&cases.front());
    std::sort(order.begin(), order.end(), [&](Trial* a, Trial* b) { return median(a) < median(b); });
    for (const Trial* c : order)
        std::printf("%-8s %d %d %-15s %9.3f %9.3f %9.3f %+8.2f%% exact=%zu\n", type, NE, n, c->name,
                    median(c), c->us.front(), c->us.back(), 100.f * (median(c) / base - 1.f), cols * NE * 5);
    std::fflush(stdout);
    check(hipEventDestroy(t0)); check(hipEventDestroy(t1));
    check(hipFree(buf)); check(hipFree(offs)); check(hipFree(ent)); check(hipFree(count));
}
template<int T>
void test(const char* type, int samples, int launches) {
    constexpr size_t matrix = kDim * kFf / 256 * Ty<T>::B;
    constexpr size_t stride = T == kQ3_K ? matrix : 2 * matrix;
    std::mt19937 rng(1214 + T);
    std::vector<uint8_t> weights(10 * stride);
    for (auto& v : weights) v = (uint8_t) rng();
    for (size_t j = T == kQ3_K ? 108 : 0; j < weights.size(); j += Ty<T>::B) {
        const uint16_t scale = (uint16_t) (0x0b00u + rng() % 0x800);
        std::memcpy(&weights[j], &scale, sizeof(scale));
    }
    uint8_t* blobs = upload(weights);
    std::vector<unsigned long long> addresses(10);
    for (int i = 0; i < 10; ++i) addresses[i] = (unsigned long long) (blobs + i * stride);
    auto* plan = upload(addresses);
    std::vector<int8_t> x(T == kQ3_K ? 16 * kFf : 2 * kDim);
    std::vector<float> d(x.size() / 32);
    for (auto& v : x) v = (int8_t) rng();
    for (auto& v : d) v = .002f + .00001f * (float) (rng() % 200);
    auto* q = upload(x);
    auto* scales = upload(d);
    Args a{};
    a.tg = T; a.td = kQ3_K;
    a.tr[1] = matrix; a.tr[2] = 0;
    a.n_embd = kDim; a.n_ff = kFf; a.limit = 10.0f;
    a.plan_ptr = plan; a.xq = a.hq = q; a.xd = a.hd = scales;
    screen<T, 1>(type, samples, launches, 0, a, rng);
    screen<T, 2>(type, samples, launches, 1, a, rng);
    screen<T, 2>(type, samples, launches, 3, a, rng);
    check(hipFree(blobs)); check(hipFree(plan)); check(hipFree(q)); check(hipFree(scales));
}
}  // namespace
int main(int argc, char** argv) {
    if (argc != 4) return 2;
    const int dev = std::atoi(argv[1]), samples = std::atoi(argv[2]), launches = std::atoi(argv[3]);
    if (samples < 1 || !(samples & 1) || launches < 1) return 2;
    check(hipSetDevice(dev));
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, dev));
    if (std::strncmp(prop.gcnArchName, "gfx906", 6) || (prop.gcnArchName[6] && prop.gcnArchName[6] != ':')) return 2;
    std::printf("%s GPU%d, %d samples x %d calls, timing in us\n", prop.gcnArchName, dev, samples, launches);
    std::puts("type     NE groups mode-threads-unroll-barrier median min max delta");
#if !QUAD_ONLY
    test<kIQ2_XXS>("IQ2_XXS", samples, launches);
    test<kIQ2_XS>("IQ2_XS", samples, launches);
#endif
    test<kQ3_K>("Q3_K", samples, launches);
}
"""


QUAD = r"""
// In Q3_K, four 16-weight halves share the same 16 bytes of low
// codes and the same 16 high-bit bytes. Put those four lanes next
// to one another so that each can fetch a quarter of both vectors.
namespace mi50_iq {
template<int I>
__device__ __forceinline__ uint32_t quad_read(uint32_t x) {
#if defined(__gfx906__)
    return __builtin_amdgcn_mov_dpp(x, 0x55 * I, 15, 15, false);
#else
    return __shfl_sync(0xffffffffu, x, I, 4);
#endif
}

template<int NE, int NT, int Unroll, bool Barrier>
__global__ void __launch_bounds__(NT) quad_down(const Args a) {
    const uint8_t* blob;
    int m0, m1;
    if (!group(a, blockIdx.y, blob, m0, m1)) return;
    const int row = blockIdx.x * (NT / 32) + (threadIdx.x >> 5);
    // Each group of 16 lanes owns one 256-weight block. Bits 3, 1
    // and 0 select the original sub-block. Bit 2 selects its half.
    const int lane = threadIdx.x & 31, half_id = (lane >> 2) & 1;
    const int ib = ((lane >> 1) & 4) + (lane & 3);
    const int sc = 2 * ib + half_id;
    Weight* w = (Weight*) blob + a.tr[2] + (size_t) row * row_bytes_t<kQ3_K>(kFf);
    for (int m = m0; m < m1; m += NE) {
        int e[NE];
        float acc[NE] = {};
#pragma unroll
        for (int i = 0; i < NE; ++i)
            e[i] = m + i < m1 && a.grp_ptr ? a.grp_ent[m + i] : m + i;
#pragma unroll Unroll
        for (int blk = lane >> 4; blk < kFf / 256; blk += 2) {
            Weight* b = w + blk * Ty<kQ3_K>::B;
            const uint32_t lo = weight2<uint32_t>(b + 32 + 4 * (lane & 15));
            const uint32_t hi = weight2<uint32_t>(b + 4 * (lane & 7));
            const uint32_t l = b[96 + (sc & 7)] >> ((sc & 8) >> 1);
            const uint32_t h = b[104 + (sc & 3)] >> ((sc & 12) >> 1);
            const uint16_t dbits = weight2<uint16_t>(b + 108);
            int4 act[NE];
            float dx[NE];
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                if (m + i >= m1) continue;
                const int p = e[i] * (kFf / 32) + blk * 8 + ib;
                act[i] = ((const int4*) a.hq)[2 * p + half_id];
                dx[i] = a.hd[p];
            }
#if defined(__gfx906__) && __has_builtin(__builtin_amdgcn_sched_barrier)
            if constexpr (Barrier) __builtin_amdgcn_sched_barrier(0);
#endif
            const int scale = (int) ((l & 15u) | ((h & 3u) << 4)) - 32;
            const float d = __half2float(__ushort_as_half(dbits));
            const int shift = 2 * (ib & 3);
            const auto code = [=](uint32_t low, uint32_t high) {
                return (int) (((low >> shift) & 0x03030303u) | (((~high >> ib) & 0x01010101u) * 0xFCu));
            };
            const int q0 = code(quad_read<0>(lo), quad_read<0>(hi));
            const int q1 = code(quad_read<1>(lo), quad_read<1>(hi));
            const int q2 = code(quad_read<2>(lo), quad_read<2>(hi));
            const int q3 = code(quad_read<3>(lo), quad_read<3>(hi));
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                if (m + i >= m1) continue;
                const int4 x = act[i];
                const int a0 = __dp4a(q1, x.y, __dp4a(q0, x.x, 0));
                const int a1 = __dp4a(q3, x.w, __dp4a(q2, x.z, 0));
                const int part = scale * (a0 + a1);
                // Only lanes with bit 2 clear contribute to the output.
#if defined(__gfx906__)
                const int dot = part + __builtin_amdgcn_mov_dpp(part, 0x12c, 15, 15, false);
#else
                const int dot = part + __shfl_xor_sync(0xffffffffu, part, 4);
#endif
                acc[i] = fmaf(dx[i], __fmul_rn(d, (float) dot), acc[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            if (m + i >= m1) continue;
            float v = acc[i];
            // XOR 16, 8, 2, 1 is the original XOR 8, 4, 2, 1 reduction
            // under the new layout. Skip bit 2, already summed above.
            v += __shfl_xor_sync(0xffffffffu, v, 16);
#if defined(__gfx906__)
            v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 15, 15, false));
            v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 15, 15, false));
            v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 15, 15, false));
#else
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
#endif
            if (lane == 0) a.part[e[i] * kDim + row] = v;
        }
    }
}
}  // namespace mi50_iq
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd(), help="repository or engine directory")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--samples", type=int, default=7, help="odd number of measured rounds")
    p.add_argument("--launches", type=int, default=48)
    p.add_argument("--hipcc", default=shutil.which("hipcc") or "/opt/rocm/bin/hipcc")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--emit", type=Path, help="only write the standalone .cu source")
    mode.add_argument("--build-only", type=Path, help="only compile a standalone executable")
    p.add_argument("--quad", action="store_true", help="screen Q3_K four-lane loads only")
    args = p.parse_args()
    if args.samples < 1 or args.samples % 2 == 0 or args.launches < 1 or args.device < 0:
        p.error("use an odd positive sample count, positive launch count and nonnegative device")
    engine = args.root.resolve()
    if (engine / "engine").is_dir():
        engine = engine / "engine"
    unit = source(engine, args.quad)
    if args.emit:
        args.emit.write_text(unit, encoding="utf-8")
        return
    with tempfile.TemporaryDirectory() as tmp:
        cu, exe = Path(tmp) / "gpu11.cu", Path(tmp) / "gpu11"
        if args.build_only:
            exe = args.build_only.resolve()
        cu.write_text(unit, encoding="utf-8")
        start = time.monotonic()
        subprocess.run([args.hipcc, "-O3", "-std=c++17", "--offload-arch=gfx906", "-x", "hip",
                        "-DSTRATA_USE_HIP=1", "-DSTRATA_EXPERIMENTAL_GFX906=1",
                        "-I", engine / "include/strata/hip_compat", "-I", engine / "include",
                        "-I", engine / "third_party/ggml",
                        cu, "-o", exe], check=True)
        print(f"Compiled {len(unit)} chars in {time.monotonic() - start:.2f} s", file=sys.stderr)
        if args.build_only:
            return
        subprocess.run([exe, str(args.device), str(args.samples), str(args.launches)], check=True)


if __name__ == "__main__":
    main()
