#!/usr/bin/env python3
"""Emit a parity-checked gfx906 gate/up screen. Build as in mi50_expert13.py.

The low two mode bits select ordinary/bit-select/pre-expanded sign application.
Bit 2 stages activations in LDS. One launch covers five experts per token.
"""
import argparse
from pathlib import Path

if __package__:
    from . import mi50_gpu11_tune as sweep
else:
    import mi50_gpu11_tune as sweep


CASES = r"""
#define CASE(t,m,u,b) { #t "-" #m "-" #u "-" #b, candidate<T,NE,t,m,u,b>, {} }
#define MODES(t,u,b) CASE(t,1,u,b), CASE(t,2,u,b), CASE(t,4,u,b), CASE(t,5,u,b), CASE(t,6,u,b)
    std::vector<Trial> cases = {
        {"production", production<T, NE>, {}},
        MODES(128,1,0), MODES(256,1,0), MODES(512,1,0),
        MODES(256,1,1), MODES(256,5,1),
    };
#undef MODES
#undef CASE
"""

TABLE = r"""
    static_assert(T == kIQ2_XXS || T == kIQ2_XS);
    constexpr bool stage = Mode & 4;
    constexpr int groups = kDim / 32;
    __shared__ int4 cache[stage ? NE * 2 * groups : 1];
    __shared__ float scales[stage ? NE * groups : 1];
    using Pair = typename std::conditional<(Mode & 3) == 2, uint4, uint2>::type;
    __shared__ Pair tab[Ty<T>::TAB / 2];
    __shared__ uint2 signs[128];
    const uint2* src = (const uint2*) (T == kIQ2_XXS ? iq2xxs_grid : iq2xs_grid);
    for (int p = threadIdx.x; p < Ty<T>::TAB / 2; p += NT) {
        const uint2 g = src[p];
        if constexpr ((Mode & 3) == 2)
            tab[p] = {g.x, g.y, 0x01010100u - g.x, 0x01010100u - g.y};
        else tab[p] = g;
    }
"""

STAGE = r"""
        if constexpr (stage) {
            if (m > m0) __syncthreads();
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                if (m + i >= m1) continue;
                const int xr = a.grp_ptr ? e[i] >> 3 : 0;
                for (int p = threadIdx.x; p < groups; p += NT) {
                    const int4* x = (const int4*) (a.xq + (xr * groups + p) * 32);
                    cache[2 * i * groups + p] = x[0];
                    cache[(2 * i + 1) * groups + p] = x[1];
                    scales[i * groups + p] = a.xd[xr * groups + p];
                }
            }
            __syncthreads();
        }
"""

SIGN = r"""
        const auto g = grid[code];
        const uint2 mask = signs[sign];
        if constexpr ((Mode & 3) == 0) {
            s.q[2 * l] = apply_mask(g.x, mask.x);
            s.q[2 * l + 1] = apply_mask(g.y, mask.y);
        } else {
            // Every grid byte is positive, so each byte subtraction
            // borrows exactly one from its neighbour (including byte 0).
            uint32_t nx, ny;
            if constexpr ((Mode & 3) == 2) {
                nx = g.z; ny = g.w;
            } else {
                nx = 0x01010100u - g.x;
                ny = 0x01010100u - g.y;
            }
            s.q[2 * l] = (nx & mask.x) | (g.x & ~mask.x);
            s.q[2 * l + 1] = (ny & mask.y) | (g.y & ~mask.y);
        }
"""


def candidate(engine):
    inc = (engine / "src/dsv41_mi50/ds4_iq_hip_mi50.inc").read_text(encoding="utf-8")
    unpack = sweep.part(inc, "template <int T, bool Select = false>\n__device__ __forceinline__ void unpack_iq2(",
                        "// Only logical lane 0")
    unpack = unpack.replace("template <int T, bool Select = false>", "template <int T, int Mode, class Pair>")
    unpack = unpack.replace("unpack_iq2(", "decode13(").replace("const uint2* grid", "const Pair* grid")
    unpack = unpack.replace(sweep.part(unpack, "        const uint2 g = grid[code]", "    }\n    if constexpr"), SIGN)
    gate = sweep.part(inc, "template <int T, int NE, int NT =", "__device__ __forceinline__ int sibling(")
    gate = gate.replace("int NT = kThreads", "int NT, int Mode").replace(" gate(", " gate13(")
    gate = gate.replace(sweep.part(gate, "    __shared__ __align__", "    for (int si"), TABLE)
    gate = gate.replace("#pragma unroll Unroll", STAGE + "#pragma unroll Unroll")
    gate = gate.replace("lo[i] = x[0];", "lo[i] = stage ? cache[2 * i * groups + kb] : x[0];")
    gate = gate.replace("hi[i] = x[1];", "hi[i] = stage ? cache[(2 * i + 1) * groups + kb] : x[1];")
    gate = gate.replace("dx[i] = a.xd[p];", "dx[i] = stage ? scales[i * groups + kb] : a.xd[p];")
    gate = gate.replace("unpack_iq2<T, Select>", "decode13<T, Mode>").replace("(const uint2*) tab,", "tab,")
    return "namespace mi50_iq {\n" + unpack + gate + "}  // namespace mi50_iq\n"


def source(engine):
    base = sweep.source(engine)
    reference = (engine / "src/dsv41_mi50/ds4_iq_hip_mi50.inc").read_text(encoding="utf-8")
    prefix = base[:base.index(sweep.variants(reference))]
    runner = sweep.RUNNER
    runner = runner.replace(sweep.part(runner, "template<int T, int NE>\nvoid reference(",
                                       "struct Trial {"), r"""
template<int T, int NE, int NT, int Mode, int U, bool B>
void candidate(Args a, int n) {
    const dim3 grid(kFf / (NT / 32), n);
    if constexpr (Mode == 1) strata_ds4_launch(gate<T, NE, NT, U, B, true>, grid, NT, 0, nullptr, a);
    else strata_ds4_launch(gate13<T, NE, NT, Mode, U, B>, grid, NT, 0, nullptr, a);
}
template<int T, int NE>
void production(Args a, int n) {
    if constexpr (T == kIQ2_XS && NE == 1)
        strata_ds4_launch(gate<T, NE>, dim3(kFf / kRows, n), kThreads, 0, nullptr, a);
    else launch_decode<T, NE>(a, n, nullptr);
}
""")
    runner = runner.replace(sweep.part(runner, "#if QUAD_ONLY", "    constexpr size_t cols"), CASES)
    runner = runner.replace("if (argc != 4)", "if (argc != 2 && argc != 4)")
    runner = runner.replace("samples = std::atoi(argv[2]), launches = std::atoi(argv[3])",
                            "samples = argc > 2 ? std::atoi(argv[2]) : 7, launches = argc > 3 ? std::atoi(argv[3]) : 32")
    runner = runner.replace("mode-threads-unroll-barrier", "threads-mode-unroll-barrier")
    runner = runner.replace('    test<kQ3_K>("Q3_K", samples, launches);', '')
    return "\n".join(("#include <type_traits>", prefix, candidate(engine), "#define QUAD_ONLY 0", runner))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--emit", type=Path, required=True)
    opt = ap.parse_args()
    opt.emit.write_text(source(opt.root / "engine"), encoding="utf-8")
