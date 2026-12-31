// Q5_K decode for small batches of 1214 attention, shared and head rows.
// Each 32-lane group keeps the same k blocks and FP32 reduction order as
// mv_kernel. A quad covers four consecutive sub-blocks in one GGML block.
namespace mi50_gemv {
template<int P>
__device__ __forceinline__ uint32_t permute(uint32_t x) {
#if defined(__gfx906__)
    return __builtin_amdgcn_mov_dpp(x, P, 15, 15, false);
#else
    return __shfl_sync(0xffffffffu, x, (P >> (2 * (threadIdx.x & 3))) & 3, 4);
#endif
}
template<int P>
__device__ __forceinline__ uint4 gather(uint4 v) {
    return make_uint4(permute<P>(v.x), permute<P>(v.y), permute<P>(v.z), permute<P>(v.w));
}

// Each lane reads its part of the high bits. A pair of lanes reads the
// two halves of the same low nibbles. No exchange crosses a Q5_K block.
// Mode bits share high bits (1), low nibbles (2) and header (4),
// pack the scales and specialize the dot (8), or rotate high bits (16).
template<int Mode>
__device__ __forceinline__ void unpack(const uint8_t* w, int ib, Sub& s) {
    const uint4* words = (const uint4*) w;
    uint4 lo0, lo1, hi0, hi1;
    if constexpr (Mode & 2) {
        const uint4 v = words[3 + ib];
        lo0 = gather<0xa0>(v);  // lanes 0,0,2,2
        lo1 = gather<0xf5>(v);  // lanes 1,1,3,3
    } else {
        lo0 = words[3 + (ib & ~1)];
        lo1 = words[4 + (ib & ~1)];
    }
    if constexpr (Mode & 1) {
        const uint2 h = ((const uint2*) (w + 16))[ib & 3];
        hi0 = make_uint4(permute<0x00>(h.x), permute<0x00>(h.y), permute<0x55>(h.x), permute<0x55>(h.y));
        hi1 = make_uint4(permute<0xaa>(h.x), permute<0xaa>(h.y), permute<0xff>(h.x), permute<0xff>(h.y));
    } else {
        hi0 = words[1];
        hi1 = words[2];
    }
    uint4 hdr;
    if constexpr (Mode & 4) {
        const uint32_t a = ((const uint32_t*) w)[ib & 3];
        hdr = make_uint4(permute<0x00>(a), permute<0x55>(a), permute<0xaa>(a), permute<0xff>(a));
    } else {
        hdr = words[0];
    }
    const int sh = 8 * (ib & 3);
    const uint32_t b0 = (hdr.y >> sh) & 255u, b1 = (hdr.z >> sh) & 255u, b2 = (hdr.w >> sh) & 255u;
    int sc, mn;
    if constexpr (Mode & 8) {
        // Put both six-bit scales in a single packed word so one mask
        // selects the lower vs upper four sub-blocks without divergence.
        const uint32_t both = b0 | (b1 << 8);
        const uint32_t top = ((both >> 2) & 0x3030u) | ((b2 | (b2 << 4)) & 0x0f0fu);
        const uint32_t sel = 0u - (unsigned) (ib >> 2);
        const uint32_t pair = (both & ~sel) | (top & sel);
        sc = pair & 63;
        mn = (pair >> 8) & 63;
    } else {
        sc = ib < 4 ? b0 & 63u : (b2 & 15u) | ((b0 >> 6) << 4);
        mn = ib < 4 ? b1 & 63u : (b2 >> 4) | ((b1 >> 6) << 4);
    }
    s.d = __half2float(__ushort_as_half((uint16_t) hdr.x));
    s.m0 = s.m1 = __half2float(__ushort_as_half((uint16_t) (hdr.x >> 16))) * (float) mn;
    s.s0 = s.s1 = sc;
    const uint32_t l[] = {lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w};
    const uint32_t h[] = {hi0.x, hi0.y, hi0.z, hi0.w, hi1.x, hi1.y, hi1.z, hi1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t nibble = (l[i] >> (4 * (ib & 1))) & 0x0f0f0f0fu;
        if constexpr (Mode & 16) {
            const unsigned rot = (ib + 28) & 31;
            const uint32_t high = (h[i] >> rot) | (h[i] << ((32 - rot) & 31));
            s.q[i] = nibble | (high & 0x10101010u);
        } else {
            s.q[i] = nibble | (((h[i] >> ib) & 0x01010101u) << 4);
        }
    }
}

__device__ __forceinline__ float q5_dot(const Sub& sub, const int4 a, const int4 b, const int16_t* xs) {
    // All target jobs have the two 16-value sums from q8_quant_multi.
    // The Q5_K scale is shared by both halves. Preserve all FP roundings.
    const int la = __dp4a(sub.q[1], a.y, __dp4a(sub.q[0], a.x, 0));
    const int lb = __dp4a(sub.q[3], a.w, __dp4a(sub.q[2], a.z, 0));
    const int ha = __dp4a(sub.q[5], b.y, __dp4a(sub.q[4], b.x, 0));
    const int hb = __dp4a(sub.q[7], b.w, __dp4a(sub.q[6], b.z, 0));
    const float prod = __fmul_rn(sub.d, (float) (sub.s0 * ((la + lb) + (ha + hb))));
    const float bias = __fadd_rn(__fmul_rn(sub.m0, (float) xs[0]), __fmul_rn(sub.m1, (float) xs[1]));
    return __fsub_rn(prod, bias);
}

template<int NC, int NT, int Mode, int K = 0>
__global__ void __launch_bounds__(NT) q5(const Jobs jobs) {
    static_assert(NT % 64 == 0 && (NC == 1 || NC == 2));
    const MvJob& b = jobs.j[blockIdx.y];
    const int row = blockIdx.x * (NT / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= b.n) return;
    const uint8_t* w = b.w + (size_t) row * b.ld;
    const int k = K ? K : b.k, count = k / 32;
    float sum[NC] = {};
    for (int kb = lane; kb < count; kb += 32) {
        const uint8_t* block = w + (kb >> 3) * Ty<kQ5_K>::B;
        Sub s;
        unpack<Mode>(block, lane & 7, s);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int pos = c * count + kb;
            const int4* x = (const int4*) (b.xq + pos * 32);
            const int16_t* xs = b.xs + 2 * pos;
            const float dot = (Mode & 8) ? q5_dot(s, x[0], x[1], xs) : sub_dot<kQ5_K>(s, x[0], x[1], xs);
            sum[c] = fmaf(b.xd[pos], dot, sum[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = mi50_iq::reduce_gate(sum[c]);
        if (!lane) b.y[c * b.ycs + row] = b.alpha * v + (b.bias ? b.bias[row] : 0.0f);
    }
}

// Select only homogeneous 1214 GEMV calls. Other shapes and optional
// activation sums must retain the general mv_kernel path.
inline bool eligible(const Jobs& jobs, int nj, int n, int nc) {
    if (nj <= 0 || nj > kMaxJobs || (nc != 1 && nc != 2)) return false;
    const int k = jobs.j[0].k;
    if (!((nj == 1 && ((k == 1280 && n == 32768) || (k == 2304 && n == 5120) ||
                       (k == 8192 && n == 5120) || (k == 5120 && n == 129280))) ||
          (nj == 2 && k == 5120 && n == 2304) || (nj == 8 && k == 4096 && n == 1024))) return false;
    for (int j = 0; j < nj; ++j) {
        const MvJob& a = jobs.j[j];
        if (a.n != n || a.k != k || a.type != kQ5_K || a.ncol != nc || !a.xs ||
            !a.w || !a.xq || !a.xd || !a.y || a.ld != row_bytes_t<kQ5_K>(k) ||
            (((uintptr_t) a.w | (uintptr_t) a.xq) & 15u)) return false;
    }
    return true;
}

// DS4_MI50_GEMV=1 for one column, 2 for two, 3 for both.
inline bool enabled(int nc) {
    static const int flags = [] {
        const char* v = std::getenv("DS4_MI50_GEMV");
        return v && v[0] >= '1' && v[0] <= '3' && !v[1] ? v[0] - '0' : 0;
    }();
    if ((nc != 1 && nc != 2) || !(flags & nc)) return false;
    static thread_local int last = -1;
    static thread_local bool match = false;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
    if (dev != last) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
        match = std::strncmp(p.gcnArchName, "gfx906", 6) == 0 &&
                (!p.gcnArchName[6] || p.gcnArchName[6] == ':') && p.warpSize == 64;
        last = dev;
    }
    return match;
}
// Winners from the two MI50s. For one column the longest reduction
// prefers a single wave and a dynamic loop. Others benefit from fixed K.
template<int NC, int K>
inline void launch(const Jobs& jobs, int nj, int n, cudaStream_t s) {
    constexpr bool single_wave = NC == 1 && K == 8192;
    constexpr int nt = single_wave ? 64 : 128;
    constexpr int mode = NC == 1 ? (single_wave ? 7 : 3) : (K == 4096 || K == 8192 ? 31 : 15);
    constexpr int rows = nt / 32;
    const dim3 grid((n + rows - 1) / rows, nj);
    strata_ds4_launch(q5<NC, nt, mode, single_wave ? 0 : K>, grid, nt, 0, s, jobs);
}

template<int NC>
inline bool dispatch(const Jobs& jobs, int nj, int n, cudaStream_t s) {
    switch (jobs.j[0].k) {
        case 1280: launch<NC, 1280>(jobs, nj, n, s); break;
        case 2304: launch<NC, 2304>(jobs, nj, n, s); break;
        case 4096: launch<NC, 4096>(jobs, nj, n, s); break;
        case 5120: launch<NC, 5120>(jobs, nj, n, s); break;
        case 8192: launch<NC, 8192>(jobs, nj, n, s); break;
        default: return false;
    }
    return true;
}
}  // namespace mi50_gemv
