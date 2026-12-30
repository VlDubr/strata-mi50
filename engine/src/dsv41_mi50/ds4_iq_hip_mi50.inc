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

// GGUF blocks are aligned to two bytes. Never cast them to a more strictly
// aligned pointer. Both reads are exactly within the selected block.
template <class V>
__device__ __forceinline__ V read_packed(const uint8_t* src) {
    V v;
    __builtin_memcpy(&v, src, sizeof(v));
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

template <int T>
__device__ __forceinline__ void unpack_iq2(const uint8_t* b, int ib, const uint2* grid,
                                           const uint2* signs, Sub& s) {
    const uint2 q = read_packed<uint2>(b + 2 + 8 * ib);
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
        s.q[2 * l] = apply_mask(g.x, mask.x);
        s.q[2 * l + 1] = apply_mask(g.y, mask.y);
    }
    if constexpr (T == kIQ2_XXS) {
        s.s0 = s.s1 = 2 * (int) (q.y >> 28) + 1;
    } else {
        const int sc = b[66 + ib];
        s.s0 = 2 * (sc & 15) + 1;
        s.s1 = 2 * (sc >> 4) + 1;
    }
    s.d = h2f(b) * 0.125f;
}

template <int T, int NE>
__global__ void __launch_bounds__(kThreads) gate(const Args a) {
    const uint8_t* blob;
    int m0, m1;
    if (!group(a, blockIdx.y, blob, m0, m1)) return;
    __shared__ __align__(16) uint32_t tab[Ty<T>::TAB];
    __shared__ uint2 signs[128];
    load_tab<T>(tab);
    if (threadIdx.x < 128) {
        const uint32_t bits = ksigns8(threadIdx.x);
        signs[threadIdx.x] = make_uint2(byte_mask(bits), byte_mask(bits >> 4));
    }
    __syncthreads();
    const int row = blockIdx.x * kRows + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, ib = lane & 7;
    const size_t offset = (size_t) row * row_bytes_t<T>(kDim);
    const uint8_t *g = blob + a.tr[0] + offset, *u = blob + a.tr[1] + offset;
    for (int m = m0; m < m1; m += NE) {
        // Most groups in a window of two tokens contain just one entry.
        // Uniform register loads avoid staging entry indices through LDS.
        int e[NE];
        float ag[NE] = {}, au[NE] = {};
#pragma unroll
        for (int i = 0; i < NE; ++i)
            e[i] = m + i < m1 && a.grp_ptr ? a.grp_ent[m + i] : m + i;
#pragma unroll 1
        for (int j = 0; j < kDim / (32 * 32); ++j) {
            const int blk = (lane >> 3) + 4 * j, kb = lane + 32 * j;
            Sub sg, su;
            unpack_iq2<T>(g + blk * Ty<T>::B, ib, (const uint2*) tab, signs, sg);
            unpack_iq2<T>(u + blk * Ty<T>::B, ib, (const uint2*) tab, signs, su);
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                if (m + i >= m1) continue;
                const int xr = a.grp_ptr ? e[i] >> 3 : 0;
                const int p = xr * (kDim / 32) + kb;
                const int4* x = (const int4*) (a.xq + p * 32);
                const int4 lo = x[0], hi = x[1];
                const float scale = a.xd[p];
                ag[i] = fmaf(scale, sub_dot<T>(sg, lo, hi), ag[i]);
                au[i] = fmaf(scale, sub_dot<T>(su, lo, hi), au[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            if (m + i >= m1) continue;
            const float gv = lanes_sum<1>(ag[i]), uv = lanes_sum<1>(au[i]);
            if (lane == 0) a.h[e[i] * kFf + row] = swiglu(gv, uv, a.limit);
        }
    }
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
    const uint8_t* w = blob + a.tr[2] + (size_t) row * row_bytes_t<kQ3_K>(kFf);
    for (int m = m0; m < m1; m += NE) {
        int e[NE];
        float acc[NE] = {};
#pragma unroll
        for (int i = 0; i < NE; ++i)
            e[i] = m + i < m1 && a.grp_ptr ? a.grp_ent[m + i] : m + i;
#pragma unroll 1
        for (int blk = old_lane >> 3; blk < kFf / 256; blk += 2) {
            const uint8_t* b = w + blk * Ty<kQ3_K>::B;
            const uint8_t* base = b + 16 * half_id;
            const uint4 low = read_packed<uint4>(base + 32 + 32 * (ib >> 2));
            const uint4 high = read_packed<uint4>(base);
            const int scale = q3k_scale(b + 96, 2 * ib + half_id);
            const float d = h2f(b + 108);
            const int shift = 2 * (ib & 3);
            const auto code = [=](uint32_t l, uint32_t h) {
                return (int) (((l >> shift) & 0x03030303u) | (((~h >> ib) & 0x01010101u) * 0xFCu));
            };
            const int q0 = code(low.x, high.x), q1 = code(low.y, high.y);
            const int q2 = code(low.z, high.z), q3 = code(low.w, high.w);
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                if (m + i >= m1) continue;
                const int p = e[i] * (kFf / 32) + blk * 8 + ib;
                const int4 h = ((const int4*) a.hq)[2 * p + half_id];
                const int a0 = __dp4a(q1, h.y, __dp4a(q0, h.x, 0));
                const int a1 = __dp4a(q3, h.w, __dp4a(q2, h.z, 0));
                const int part = scale * (a0 + a1);
                const int dot = part + __shfl_xor_sync(0xffffffffu, part, 1);
                acc[i] = fmaf(a.hd[p], __fmul_rn(d, (float) dot), acc[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            if (m + i >= m1) continue;
            float v = acc[i];
            // Reference down_kernel uses XOR 8,4,2,1 on 16 lanes. Double
            // each distance so that the two copies never sum together.
#pragma unroll
            for (int o = 16; o >= 2; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) a.part[e[i] * kDim + row] = v;
        }
    }
}
}  // namespace mi50_iq
