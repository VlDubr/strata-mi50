#!/usr/bin/env python3
"""Compare MI50 1214 Q3_K alternatives with perf12b on an idle gfx906 device.

python3 tools/mi50_expert13.py --emit /tmp/expert13.cu
hipcc -O3 -std=c++17 -x hip --offload-arch=gfx906 -DSTRATA_USE_HIP=1 \
    -DSTRATA_EXPERIMENTAL_GFX906=1 -Iengine/include/strata/hip_compat \
    -Iengine/include -Iengine/third_party/ggml /tmp/expert13.cu -o /tmp/expert13
/tmp/expert13 1
"""
import argparse
from pathlib import Path

if __package__:
    from . import mi50_gpu11_tune as sweep
else:
    import mi50_gpu11_tune as sweep


CASES = r"""
#define CASE(t,m,u) { #t "-" #m "-" #u, candidate<NE,t,m,u>, {} }
#define MODES(t,u) CASE(t,0,u), CASE(t,1,u), CASE(t,2,u), CASE(t,3,u)
    std::vector<Trial> cases = {
        {"production", production<T, NE>, {}},
        MODES(64,1), MODES(128,1), MODES(256,1), MODES(512,1),
        MODES(64,3), MODES(128,3), MODES(256,3),
    };
#undef MODES
#undef CASE
"""


PACKED = r"""
#define CASE(t,m,u) { #t "-" #m "-" #u, candidate<NE,t,m,u>, {} }
#define MODES(t,u) CASE(t,1,u), CASE(t,5,u), CASE(t,7,u), CASE(t,9,u), CASE(t,13,u), CASE(t,17,u), \
                   CASE(t,21,u), CASE(t,25,u), CASE(t,29,u), CASE(t,31,u), CASE(t,33,u), CASE(t,41,u), \
                   CASE(t,49,u), CASE(t,57,u)
    std::vector<Trial> cases = {
        {"production", production<T, NE>, {}},
        MODES(256,1), MODES(256,3),
    };
#undef MODES
#undef CASE
"""



SELECTED = r"""
    std::vector<Trial> cases = {
        {"production", production<T, NE>, {}},
        {"expert13", selected<T, NE>, {}},
    };
"""

# The two screens share a decoder and reduction. The second screen issues
# the Q8 loads before unpacking the codes. Optional Mode bits change only
# staging (1), the scale read (2), a paired fetch (4), a scheduling fence
# (8), v_perm (16) and a single uint4 fetch shared across a quad (32).
LOADS = r"""            // Four lanes in each quad need the same 16 low bytes, 16 high
            // bytes and 14 scale bytes. Offer a single vector fetch with
            // one role per lane, or split the loads by type.
            uint4 all{};
            uint2 pair{};
            uint32_t lo = 0, hi = 0;
            const int low_off = 32 + 4 * (lane & 12), high_off = 4 * (lane & 4);
            if constexpr (Mode & 32) {
                const int role = lane & 3;
                const int off = role == 0 ? low_off : role == 1 ? high_off : 94;
                all = weight2<uint4>(b + off);
            } else if constexpr (Mode & 4) {
                pair = weight2<uint2>(b + ((lane & 2) ? high_off : low_off) + 8 * (lane & 1));
            } else {
                lo = weight2<uint32_t>(b + 32 + 4 * lane);
                hi = weight2<uint32_t>(b + 4 * (lane & 7));
            }
"""
PREFETCH = r"""            int4 activation[NE];
            float dxs[NE];
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                if (m + i >= m1) continue;
                const int p = (stage ? i : e[i]) * subblocks + blk * 8 + ib;
                activation[i] = stage ? acts[2 * p + half_id] : ((const int4*) a.hq)[2 * p + half_id];
                dxs[i] = stage ? scales[p] : a.hd[p];
            }
"""
SCALES = r"""            uint32_t l, h;
            uint16_t dbits;
            if constexpr (Mode & (2 | 32)) {
                // The last four dwords include all 12 scale bytes and
                // the factor. The first two bytes overlap the low codes.
                uint32_t word = 0;
                if constexpr (!(Mode & 32)) word = weight2<uint32_t>(b + 94 + 4 * (lane & 3));
#if defined(__gfx906__) && __has_builtin(__builtin_amdgcn_sched_barrier)
                if constexpr (Mode & 8) __builtin_amdgcn_sched_barrier(0);
#endif
                const uint32_t x = Mode & 32 ? quad_read<2>(all.x) : quad_read<0>(word);
                const uint32_t y = Mode & 32 ? quad_read<2>(all.y) : quad_read<1>(word);
                const uint32_t z = Mode & 32 ? quad_read<2>(all.z) : quad_read<2>(word);
                const uint32_t t = Mode & 32 ? quad_read<2>(all.w) : quad_read<3>(word);
                const uint32_t low = (sc & 4) ? (y >> 16) | (z << 16) : (x >> 16) | (y << 16);
                l = low >> ((sc & 3) * 8 + ((sc & 8) >> 1));
                h = ((z >> 16) | (t << 16)) >> ((sc & 3) * 8 + ((sc & 12) >> 1));
                dbits = t >> 16;
            } else {
                l = b[96 + (sc & 7)] >> ((sc & 8) >> 1);
                h = b[104 + (sc & 3)] >> ((sc & 12) >> 1);
                dbits = weight2<uint16_t>(b + 108);
#if defined(__gfx906__) && __has_builtin(__builtin_amdgcn_sched_barrier)
                if constexpr (Mode & 8) __builtin_amdgcn_sched_barrier(0);
#endif
            }
"""
CODES = r"""            int q0, q1, q2, q3;
            if constexpr (Mode & 32) {
                q0 = code(quad_read<0>(all.x), quad_read<1>(all.x));
                q1 = code(quad_read<0>(all.y), quad_read<1>(all.y));
                q2 = code(quad_read<0>(all.z), quad_read<1>(all.z));
                q3 = code(quad_read<0>(all.w), quad_read<1>(all.w));
            } else if constexpr (Mode & 4) {
                q0 = code(quad_read<0>(pair.x), quad_read<2>(pair.x));
                q1 = code(quad_read<0>(pair.y), quad_read<2>(pair.y));
                q2 = code(quad_read<1>(pair.x), quad_read<3>(pair.x));
                q3 = code(quad_read<1>(pair.y), quad_read<3>(pair.y));
            } else {
                q0 = code(quad_read<0>(lo), quad_read<0>(hi));
                q1 = code(quad_read<1>(lo), quad_read<1>(hi));
                q2 = code(quad_read<2>(lo), quad_read<2>(hi));
                q3 = code(quad_read<3>(lo), quad_read<3>(hi));
            }
"""
DIRECT = r"""                const int p = (stage ? i : e[i]) * subblocks + blk * 8 + ib;
                const int4 act = stage ? acts[2 * p + half_id] : ((const int4*) a.hq)[2 * p + half_id];
                const float dx = stage ? scales[p] : a.hd[p];
"""
EARLY = r"""                const int4 act = activation[i];
                const float dx = dxs[i];
"""
LAUNCH = r"""template<int NE, int NT, int Mode, int Unroll>
inline void launch16(const Args& a, int groups, cudaStream_t s) {
    const dim3 grid(kDim / (NT / 16), groups);
    strata_ds4_launch(probe_down16<NE, NT, Mode, Unroll>, grid, NT, 0, s, a);
}
"""


def variants(inc, packed):
    kernel = sweep.part(inc, "template<int NE>\n__global__", "template<int T, int NE>\ninline void launch_expert13")
    kernel = kernel.replace("template<int NE>", "template<int NE, int NT, int Mode, int Unroll>")
    kernel = kernel.replace("__launch_bounds__(256) down16(", "__launch_bounds__(NT) probe_down16(")
    kernel = kernel.replace("constexpr int NT = 256, Unroll = NE == 1 ? 3 : 1;", "constexpr bool stage = Mode & 1;")
    kernel = kernel.replace("acts[NE * 2 * subblocks]", "acts[stage ? NE * 2 * subblocks : 1]")
    kernel = kernel.replace("scales[NE * subblocks]", "scales[stage ? NE * subblocks : 1]")
    copy = sweep.part(kernel, "        if (m > m0)", "#pragma unroll Unroll")
    kernel = kernel.replace(copy, "        if constexpr (stage) {\n" + copy + "        }\n")
    kernel = kernel.replace(sweep.part(kernel, "            const uint32_t lo = weight2", "            const int scale ="),
                            LOADS + (PREFETCH if packed else "") + SCALES)
    kernel = kernel.replace("if constexpr (NE == 1)", "if constexpr (Mode & 16)")
    kernel = kernel.replace(sweep.part(kernel, "            const int q0 =", "#pragma unroll"), CODES)
    kernel = kernel.replace(sweep.part(kernel, "                const int p = i * subblocks", "                const int a0"),
                            EARLY if packed else DIRECT)
    return "namespace mi50_iq {\n" + kernel + LAUNCH + "}\n"


def source(engine, packed=False, selected=False):
    base = sweep.source(engine, quad=True)
    reference = (engine / "src/dsv41_mi50/ds4_iq_hip_mi50.inc").read_text(encoding="utf-8")
    prefix = base[:base.index(sweep.variants(reference))]
    inc = (engine / "src/dsv41_mi50/ds4_expert13.inc").read_text(encoding="utf-8")
    runner = sweep.RUNNER
    runner = runner.replace(sweep.part(runner, "template<int T, int NE>\nvoid reference(",
                                       "template<int T, int NE>\nvoid production("), r"""
template<int NE, int NT, int Mode, int U>
void candidate(Args a, int n) {
    launch16<NE, NT, Mode, U>(a, n, nullptr);
}
template<int T, int NE>
void selected(Args a, int n) {
    launch_expert13<T, NE>(a, n, nullptr);
}
""")
    trials = SELECTED if selected else PACKED if packed else CASES
    runner = runner.replace(sweep.part(runner, "#if QUAD_ONLY", "    constexpr size_t cols"), trials)
    runner = runner.replace("    launch_decode<T, NE>(a, n, nullptr);", r"""
    if constexpr (T == kIQ2_XS && NE == 1)
        strata_ds4_launch(gate<T, NE>, dim3(kFf / kRows, n), kThreads, 0, nullptr, a);
    else launch_decode<T, NE>(a, n, nullptr);""")
    runner = runner.replace("if (argc != 4)", "if (argc != 2 && argc != 4)")
    runner = runner.replace("samples = std::atoi(argv[2]), launches = std::atoi(argv[3])",
                            "samples = argc > 2 ? std::atoi(argv[2]) : 7, launches = argc > 3 ? std::atoi(argv[3]) : 32")
    runner = runner.replace("mode-threads-unroll-barrier", "threads-mode-unroll")
    return "\n".join((prefix, inc, variants(inc, packed), "#define QUAD_ONLY " + str(int(not selected)), runner))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--emit", type=Path, required=True)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--selected", action="store_true", help="compare only the actual final IQ2 and Q3_K launches")
    group.add_argument("--packed", action="store_true", help="vector fetches, batched scheduling and byte permute")
    opt = ap.parse_args()
    opt.emit.write_text(source(opt.root / "engine", packed=opt.packed, selected=opt.selected), encoding="utf-8")
