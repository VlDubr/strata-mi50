// Opt-in 1214 expert decode on the MI50 pack path. The dimensions are fixed
// here so each lane has a constant stride and the compiler can fold row math.
// A physical wave still holds two independent logical 32-lane groups.
namespace mi50_iq {
constexpr int kDim = 5120, kFf = 2304;
constexpr int kRows = kThreads / 32;

static int mode() {
    static const int flags = [] {
        const char* v = std::getenv("DS4_MI50_IQ");
        return v && v[0] >= '1' && v[0] <= '3' && v[1] == '\0' ? v[0] - '0' : 0;
    }();
    return flags;   // 1: IQ2 gate/up, 2: Q3_K down, 3: both
}

// Plan entries contain device-global addresses,
// but the int-to-pointer conversion hides their address space from HIP/LLVM.
#if defined(__gfx906__)
using Weight = const uint8_t __attribute__((address_space(1)));
using Weight16 = const uint16_t __attribute__((address_space(1)));
#else
using Weight = const uint8_t;
using Weight16 = const uint16_t;
#endif
template <class V>
__device__ __forceinline__ V weight2(Weight* src) {
    V v;
    __builtin_memcpy(&v, (Weight16*) src, sizeof(v));
    return v;
}

__device__ __forceinline__ uint32_t byte_mask(uint32_t nibble) {
    return ((((nibble & 15u) * 0x10204080u) & 0x80808080u) >> 7) * 255u;
}

__device__ __forceinline__ int apply_mask(uint32_t g, uint32_t mask) {
    // All grid bytes are positive. Negating one byte cannot carry into
    // the next. This is the same operation as sgn4 with a cached mask.
    return (int) ((g ^ mask) + (mask & 0x01010101u));
}

template <int T, bool Select = false>
__device__ __forceinline__ void unpack_iq2(uint2 q, uint16_t dbits, int sc, const uint2* grid,
                                           const uint2* signs, Sub& s) {
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint32_t code, sign;
        if constexpr (T == kIQ2_XXS) {
            code = (q.x >> (8 * l)) & 255u;
            sign = (q.y >> (7 * l)) & 127u;
        } else {
            const uint32_t p = (l < 2 ? q.x : q.y) >> (16 * (l & 1));
            code = p & 511u;
            sign = (p >> 9) & 127u;
        }
        const uint2 g = grid[code], mask = signs[sign];
        if constexpr (Select) {
            // Every grid byte is positive. Each byte subtraction borrows
            // one from its neighbour, so a single u32 subtraction forms
            // all four negations. Select signs with gfx906 v_bfi_b32.
            s.q[2 * l] = ((0x01010100u - g.x) & mask.x) | (g.x & ~mask.x);
            s.q[2 * l + 1] = ((0x01010100u - g.y) & mask.y) | (g.y & ~mask.y);
        } else {
            s.q[2 * l] = apply_mask(g.x, mask.x);
            s.q[2 * l + 1] = apply_mask(g.y, mask.y);
        }
    }
    if constexpr (T == kIQ2_XXS) {
        s.s0 = s.s1 = 2 * (int) (q.y >> 28) + 1;
    } else {
        s.s0 = 2 * (sc & 15) + 1;
        s.s1 = 2 * (sc >> 4) + 1;
    }
    s.d = __half2float(__ushort_as_half(dbits)) * 0.125f;
}

// Only logical lane 0 stores the output. After XOR 16 the contributors to
// this lane fit in one DPP row. Rotating that row by 8 and 12 selects
// the +8 and +4 operands at every lane whose sum will reach lane 0.
__device__ __forceinline__ float reduce_gate(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
#if defined(__gfx906__)
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 15, 15, false)); // row_ror:8
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x12c, 15, 15, false)); // row_ror:12
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 15, 15, false));  // xor 2
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 15, 15, false));  // xor 1
#else
#pragma unroll
    for (int o = 8; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
#endif
    return v;
}

// Two rows of five picks with stride eight. Pair the first occurrence of a
// nonzero blob in each row. Further copies in either row compute their own
// entry, even for a repeated routing winner. Never read a padding entry.
__device__ __forceinline__ bool plan_pair17(const unsigned long long* plan, int group_id,
                                           const uint8_t*& blob, int& first, int& second) {
    const int base = group_id < 5 ? 0 : 8;
    first = group_id + (group_id < 5 ? 0 : 3);
    const auto addr = plan[first];
    if (!addr) return false;
    blob = (const uint8_t*) addr;
    second = -1;
#pragma unroll
    for (int j = 4; j >= 0; --j) {
        const int e = (base ^ 8) + j;
        if (plan[e] == addr) second = e;
    }
    if (second < 0) return true;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        if (base + j < first && plan[base + j] == addr) second = -1;
    return base == 0 || second < 0;
}

template <int T, int NE, int NT = kThreads, int Unroll = 1, bool Barrier = true, bool Select = false, bool Direct = false>
__global__ void __launch_bounds__(NT) gate(const Args a) {
    const uint8_t* blob;
    int m0, m1, first, second;
    if constexpr (Direct) {
        static_assert(NE == 2);
        if (!plan_pair17(a.plan_ptr, blockIdx.y, blob, first, second)) return;
        m0 = 0;
        m1 = 1 + (second >= 0);
    } else if (!group(a, blockIdx.y, blob, m0, m1)) return;
    __shared__ __align__(16) uint32_t tab[Ty<T>::TAB];
    __shared__ uint2 signs[128];
    if constexpr (Select) {
        const uint2* src = (const uint2*) (T == kIQ2_XXS ? iq2xxs_grid : iq2xs_grid);
        for (int p = threadIdx.x; p < Ty<T>::TAB / 2; p += NT) ((uint2*) tab)[p] = src[p];
    } else load_tab<T>(tab);
    for (int si = threadIdx.x; si < 128; si += NT) {
        const uint32_t bits = ksigns8(si);
        signs[si] = make_uint2(byte_mask(bits), byte_mask(bits >> 4));
    }
    __syncthreads();
    const int row = blockIdx.x * (NT / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, ib = lane & 7;
    const size_t offset = (size_t) row * row_bytes_t<T>(kDim);
    Weight *g = (Weight*) blob + a.tr[0] + offset, *u = (Weight*) blob + a.tr[1] + offset;
    for (int m = m0; m < m1; m += NE) {
        // Most groups in a window of two tokens contain just one entry.
        // Uniform register loads avoid staging entry indices through LDS.
        int e[NE];
        float ag[NE] = {}, au[NE] = {};
#pragma unroll
        for (int i = 0; i < NE; ++i)
            e[i] = Direct ? (i ? second : first) : (m + i < m1 && a.grp_ptr ? a.grp_ent[m + i] : m + i);
#pragma unroll Unroll
        for (int j = 0; j < kDim / (32 * 32); ++j) {
            const int blk = (lane >> 3) + 4 * j, kb = lane + 32 * j;
            // A single burst of independent weight and Q8 reads keeps the
            // first scoreboard wait from serializing two matrices.
            Weight *bg = g + blk * Ty<T>::B, *bu = u + blk * Ty<T>::B;
            const uint2 qg = weight2<uint2>(bg + 2 + 8 * ib), qu = weight2<uint2>(bu + 2 + 8 * ib);
            const uint16_t dg = weight2<uint16_t>(bg), du = weight2<uint16_t>(bu);
            const int scg = T == kIQ2_XS ? bg[66 + ib] : 0;
            const int scu = T == kIQ2_XS ? bu[66 + ib] : 0;
            int4 lo[NE], hi[NE];
            float dx[NE];
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                if (m + i >= m1) continue;
                const int xr = (Direct || a.grp_ptr) ? (e[i] >> 3) : 0;
                const int p = xr * (kDim / 32) + kb;
                const int4* x = (const int4*) (a.xq + p * 32);
                lo[i] = x[0];
                hi[i] = x[1];
                dx[i] = a.xd[p];
            }
#if defined(__gfx906__) && __has_builtin(__builtin_amdgcn_sched_barrier)
            if constexpr (Barrier) __builtin_amdgcn_sched_barrier(0);
#endif
            Sub sg, su;
            unpack_iq2<T, Select>(qg, dg, scg, (const uint2*) tab, signs, sg);
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                if (m + i < m1) ag[i] = fmaf(dx[i], sub_dot<T>(sg, lo[i], hi[i]), ag[i]);
            }
#if defined(__gfx906__) && __has_builtin(__builtin_amdgcn_sched_barrier)
            // Retire the decoded gate before expanding up. Keeping both
            // decoded matrices live at once reduces occupancy on gfx906.
            if constexpr (Barrier) __builtin_amdgcn_sched_barrier(0);
#endif
            unpack_iq2<T, Select>(qu, du, scu, (const uint2*) tab, signs, su);
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                if (m + i < m1) au[i] = fmaf(dx[i], sub_dot<T>(su, lo[i], hi[i]), au[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            if (m + i >= m1) continue;
            const float gv = reduce_gate(ag[i]), uv = reduce_gate(au[i]);
            if (lane == 0) a.h[e[i] * kFf + row] = swiglu(gv, uv, a.limit);
        }
    }
}

__device__ __forceinline__ int sibling(int v) {
#if defined(__gfx906__)
    return __builtin_amdgcn_mov_dpp(v, 0xb1, 15, 15, false);  // quad_perm:[1,0,3,2]
#else
    return __shfl_xor_sync(0xffffffffu, v, 1);
#endif
}

// Q3_K has two independently scaled halves per 32 weights. Give each
// half to one lane. Exchange exact int32 partials before applying d and
// the activation scale. Each pair then has the reference lane's bits,
// including its original sequence of 4 or 5 FMA operations.
template <int NE>
__global__ void __launch_bounds__(kThreads) down(const Args a) {
    const uint8_t* blob;
    int m0, m1;
    if (!group(a, blockIdx.y, blob, m0, m1)) return;
    const int row = blockIdx.x * kRows + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, half_id = lane & 1;
    const int old_lane = lane >> 1, ib = old_lane & 7;
    Weight* w = (Weight*) blob + a.tr[2] + (size_t) row * row_bytes_t<kQ3_K>(kFf);
    for (int m = m0; m < m1; m += NE) {
        int e[NE];
        float acc[NE] = {};
#pragma unroll
        for (int i = 0; i < NE; ++i)
            e[i] = m + i < m1 && a.grp_ptr ? a.grp_ent[m + i] : m + i;
#pragma unroll 1
        for (int blk = old_lane >> 3; blk < kFf / 256; blk += 2) {
            Weight* b = w + blk * Ty<kQ3_K>::B;
            Weight* base = b + 16 * half_id;
            const uint4 low = weight2<uint4>(base + 32 + 32 * (ib >> 2));
            const uint4 high = weight2<uint4>(base);
            // The scale index 2*ib+half_id equals lane mod 16. Use a variable
            // shift instead of branching on the upper vs lower nibble.
            const uint32_t l = b[96 + (lane & 7)] >> ((lane & 8) >> 1);
            const uint32_t h = b[104 + (lane & 3)] >> ((lane & 12) >> 1);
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
            // Issue the independent loads together before consuming any of them.
            __builtin_amdgcn_sched_barrier(0);
#endif
            const int scale = (int) ((l & 15u) | ((h & 3u) << 4)) - 32;
            const float d = __half2float(__ushort_as_half(dbits));
            const int shift = 2 * (ib & 3);
            const auto code = [=](uint32_t l, uint32_t h) {
                return (int) (((l >> shift) & 0x03030303u) | (((~h >> ib) & 0x01010101u) * 0xFCu));
            };
            const int q0 = code(low.x, high.x), q1 = code(low.y, high.y);
            const int q2 = code(low.z, high.z), q3 = code(low.w, high.w);
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                if (m + i >= m1) continue;
                const int4 h = act[i];
                const int a0 = __dp4a(q1, h.y, __dp4a(q0, h.x, 0));
                const int a1 = __dp4a(q3, h.w, __dp4a(q2, h.z, 0));
                const int part = scale * (a0 + a1);
                const int dot = part + sibling(part);
                acc[i] = fmaf(dx[i], __fmul_rn(d, (float) dot), acc[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            if (m + i >= m1) continue;
            float v = acc[i];
            // Reference down_kernel uses XOR 8,4,2,1 on 16 lanes. Double
            // each distance so that the two copies never sum together.
#pragma unroll
            for (int o = 16; o >= 2; o >>= 1) {
#if defined(__gfx906__)
                // Only lane 0 is stored. The +4 source is needed for lanes
                // 0 and 2, so a row rotate is sufficient for that step.
                if (o == 8) v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 15, 15, false));
                else if (o == 4) v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x12c, 15, 15, false));
                else if (o == 2) v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 15, 15, false));
                else
#endif
                    v += __shfl_xor_sync(0xffffffffu, v, o);
            }
            if (lane == 0) a.part[e[i] * kDim + row] = v;
        }
    }
}
}  // namespace mi50_iq
