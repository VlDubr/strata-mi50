// DS4_MI50_IQ17 (opt-in, default off): weight-load lookahead for the Q3_K down decode expert on gfx906.
//
// Included from ds4_iq.cu after ds4_expert13.inc. It replaces only the launch of the perf13 decode kernel
// (mi50_iq::launch_expert13's down16) for the fixed 5120 x 2304 shape, one or two entries a group. The IQ2 gate/up
// keeps expert13's kernel: lookahead variants of it measured 2-27% slower on both MI50s.
//
// Why: in down16 the weight reads of a block do not depend on anything the block computes, yet the source order
// issues them one step ahead of their use at best. D blocks of weights are loaded into a register ring ahead of
// their step (the loads also overlap the staging of the activations in LDS and its barrier). Occupancy is the
// price; the two winning depths are fixed here:
//   DS4_MI50_IQ17=1            enable
//   NE == 1: depth 3, NE == 2: depth 1
// Every arithmetic operation, its order and every reduction is the one of down16: results are bit exact
// (tools/mi50_iq17.py compares down17 to expert13's output word for word before timing).
#pragma once

namespace mi50_iq17 {
using namespace mi50_iq;

static bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("DS4_MI50_IQ17");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}

// ---- Q3_K down: ds4_expert13.inc down16<NE> (16 lanes a row, nine blocks, the two interleaved FMA chains) with the
// weight loads of D blocks ahead, issued before the staging of the activations and its barrier
template <int NE, int D, bool Direct = false>
__global__ void __launch_bounds__(256) down17(const Args a) {
    constexpr int NT = 256, blocks = kFf / 256, subblocks = kFf / 32;
    static_assert(blocks == 9 && D >= 1 && D <= blocks);
    const uint8_t* blob;
    int m0, m1, first, second;
    if constexpr (Direct) {
        static_assert(NE == 2);
        if (!plan_pair17(a.plan_ptr, blockIdx.y, blob, first, second)) return;
        m0 = 0;
        m1 = 1 + (second >= 0);
    } else if (!group(a, blockIdx.y, blob, m0, m1)) return;
    const int tid = threadIdx.x, row = blockIdx.x * (NT / 16) + (tid >> 4);
    const int lane = tid & 15, half_id = (lane >> 2) & 1;
    const int ib = ((lane >> 1) & 4) + (lane & 3);
    const int sc = 2 * ib + half_id;
    Weight* w = (Weight*) blob + a.tr[2] + (size_t) row * row_bytes_t<kQ3_K>(kFf);
    __shared__ int4 acts[NE * 2 * subblocks];
    __shared__ float scales[NE * subblocks];
    struct Wt {
        uint32_t lo, hi, lb, hb;
        uint16_t db;
    };
    const auto fetch = [&](int blk) {
        Weight* b = w + blk * Ty<kQ3_K>::B;
        Wt t;
        t.lo = weight2<uint32_t>(b + 32 + 4 * lane);
        t.hi = weight2<uint32_t>(b + 4 * (lane & 7));
        t.lb = b[96 + (sc & 7)];
        t.hb = b[104 + (sc & 3)];
        t.db = weight2<uint16_t>(b + 108);
        return t;
    };
    for (int m = m0; m < m1; m += NE) {
        int e[NE];
        float even[NE] = {}, odd[NE] = {};
#pragma unroll
        for (int i = 0; i < NE; ++i)
            e[i] = Direct ? (i ? second : first) : (m + i < m1 && a.grp_ptr ? a.grp_ent[m + i] : m + i);
        Wt ring[D];
#pragma unroll
        for (int j = 0; j < D; ++j) ring[j] = fetch(j);
        if (m > m0) __syncthreads();
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            if (m + i >= m1) continue;
            for (int p = tid; p < subblocks * 2; p += NT)
                acts[i * subblocks * 2 + p] = ((const int4*) a.hq)[e[i] * subblocks * 2 + p];
            for (int p = tid; p < subblocks; p += NT)
                scales[i * subblocks + p] = a.hd[e[i] * subblocks + p];
        }
        __syncthreads();
#pragma unroll
        for (int blk = 0; blk < blocks; ++blk) {
            const Wt t = ring[blk % D];
            if (blk + D < blocks) ring[blk % D] = fetch(blk + D);
            int4 single{};
            float single_scale = 0;
            if constexpr (NE == 1) {
                single = acts[2 * (blk * 8 + ib) + half_id];
                single_scale = scales[blk * 8 + ib];
            }
            const uint32_t l = t.lb >> ((sc & 8) >> 1);
            const uint32_t h = t.hb >> ((sc & 12) >> 1);
            const int scale = (int) ((l & 15u) | ((h & 3u) << 4)) - 32;
            const float d = __half2float(__ushort_as_half(t.db));
            const int shift = 2 * (ib & 3);
            const auto code = [=](uint32_t low, uint32_t high) {
                uint32_t sign;
#if defined(__gfx906__)
                if constexpr (NE == 1)
                    sign = __builtin_amdgcn_perm(0, 0xFC, (high >> ib) & 0x01010101u);
                else
#endif
                    sign = ((~high >> ib) & 0x01010101u) * 0xFCu;
                return (int) (((low >> shift) & 0x03030303u) | sign);
            };
            const int q0 = code(quad_read<0>(t.lo), quad_read<0>(t.hi));
            const int q1 = code(quad_read<1>(t.lo), quad_read<1>(t.hi));
            const int q2 = code(quad_read<2>(t.lo), quad_read<2>(t.hi));
            const int q3 = code(quad_read<3>(t.lo), quad_read<3>(t.hi));
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                if (m + i >= m1) continue;
                const int p = i * subblocks + blk * 8 + ib;
                const int4 act = NE == 1 ? single : acts[2 * p + half_id];
                const float dx = NE == 1 ? single_scale : scales[p];
                const int a0 = __dp4a(q1, act.y, __dp4a(q0, act.x, 0));
                const int a1 = __dp4a(q3, act.w, __dp4a(q2, act.z, 0));
                const int part = scale * (a0 + a1);
#if defined(__gfx906__)
                const int dot = part + __builtin_amdgcn_mov_dpp(part, 0x12c, 15, 15, false);
#else
                const int dot = part + __shfl_xor_sync(0xffffffffu, part, 4);
#endif
                const float next = fmaf(dx, __fmul_rn(d, (float) dot), even[i]);
                even[i] = odd[i];
                odd[i] = next;
            }
        }
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            if (m + i >= m1) continue;
            float v = odd[i] + even[i];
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

template <int NE, int D>
inline void launch_down17(const Args& a, int groups, cudaStream_t s) {
    strata_ds4_launch(down17<NE, D>, dim3(kDim / 16, groups), 256, 0, s, a);
}

// The engine's entry (replaces mi50_iq::launch_expert13): perf13's kernels unless DS4_MI50_IQ17=1, and then only
// the Q3_K down specialization changes (depth 3 for NE == 1, depth 1 for NE == 2).
template <int T, int NE>
inline void launch_expert(const Args& a, int groups, cudaStream_t s) {
    static_assert(NE == 1 || NE == 2);
    if constexpr (T == kQ3_K) {
        if (enabled()) {
            if constexpr (NE == 1) launch_down17<1, 3>(a, groups, s);
            else launch_down17<2, 1>(a, groups, s);
            return;
        }
    }
    mi50_iq::launch_expert13<T, NE>(a, groups, s);
}
}  // namespace mi50_iq17
