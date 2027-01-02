// Q8_0 1214 attention projections. Preserve the 32-lane row, block order,
// scale multiplication, FMA and final reduction of q8_mv_kernel.
namespace mi50_q8 {
constexpr int kBlocks = 5120 / 32;
constexpr int kStride = kBlocks * kQ8Bytes;
constexpr int kWords = 32 * kQ8Bytes / 4;

template<int Mode>
__device__ __forceinline__ float unpack(const uint32_t* w, int lane, int* v) {
    // 17 dwords cover two Q8_0 blocks. One dword contains both the
    // even block's last two bytes and the odd block's scale.
    const uint32_t* p = w + 17 * (lane >> 1) + 8 * (lane & 1);
    uint32_t a[9];
    if constexpr ((Mode & 3) == 1) {
        // Load both aligned payload fragments, then the shared word.
        const uint32_t* src = p + (lane & 1);
        uint32_t data[8];
        __builtin_memcpy(data, src, 32);
        const uint32_t mid = w[17 * (lane >> 1) + 8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t next = i < 7 ? data[i + 1] : mid;
            v[i] = lane & 1 ? data[i] : (data[i] >> 16) | (next << 16);
        }
        return __half2float(__ushort_as_half((uint16_t) (lane & 1 ? mid >> 16 : data[0])));
    } else {
        __builtin_memcpy(a, p, 36);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            v[i] = lane & 1 ? a[i+1] : (a[i] >> 16) | (a[i+1] << 16);
        return __half2float(__ushort_as_half((uint16_t) (a[0] >> (16 * (lane & 1)))));
    }
}

template<int Mode>
__device__ __forceinline__ int dot(const int* v, int4 a, int4 b) {
    if constexpr (Mode & 4) {
        // Even the largest possible 32-product sum fits in a signed int.
        const int lo = __dp4a(v[1], a.y, __dp4a(v[0], a.x, 0)) + __dp4a(v[3], a.w, __dp4a(v[2], a.z, 0));
        const int hi = __dp4a(v[5], b.y, __dp4a(v[4], b.x, 0)) + __dp4a(v[7], b.w, __dp4a(v[6], b.z, 0));
        return lo + hi;
    } else {
        int acc = __dp4a(v[0], a.x, 0);
        acc = __dp4a(v[1], a.y, acc);
        acc = __dp4a(v[2], a.z, acc);
        acc = __dp4a(v[3], a.w, acc);
        acc = __dp4a(v[4], b.x, acc);
        acc = __dp4a(v[5], b.y, acc);
        acc = __dp4a(v[6], b.z, acc);
        return __dp4a(v[7], b.w, acc);
    }
}

template<int NC, int NT, int Mode, int Unroll>
__global__ void __launch_bounds__(NT) projection(const BfJobs jobs) {
    static_assert(NT % 64 == 0 && (NC == 1 || NC == 2));
    // Flatten the ragged grid. The first 1280 rows are wq_a, followed
    // by wkv and zero to two extra Q8_0 jobs of 512 rows each.
    const int first = blockIdx.x * (NT / 32);
    const int j = first < 1280 ? 0 : 1 + (first - 1280) / 512;
    const int row = first - (j ? 1280 + (j-1)*512 : 0) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const BfJob& b = jobs.j[j];
    const uint32_t* w = (const uint32_t*) b.w + (size_t) row * (kStride / 4);
    float acc[NC] = {};
#pragma unroll Unroll
    for (int i = 0; i < kBlocks / 32; ++i) {
        const uint32_t* src = w + i * kWords;
        if constexpr (Mode & 2) {
            // Alternative for cards where contiguous VMEM loads pay for
            // the extra LDS round trip. A wave always has two full rows.
            __shared__ __align__(16) uint4 stage[NT / 32][kWords / 4];
            uint4* st = stage[threadIdx.x >> 5];
            const uint4* words = (const uint4*) src;
            __syncwarp();
            st[lane] = words[lane];
            st[lane+32] = words[lane+32];
            if (lane < 4) st[lane+64] = words[lane+64];
            __syncwarp();
            src = (const uint32_t*) st;
        }
        int v[8];
        const float dw = unpack<Mode>(src, lane, v);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int pos = c * kBlocks + i * 32 + lane;
            const int4* x = (const int4*) (b.xq + pos * 32);
            acc[c] = fmaf(dw * b.xd[pos], (float) dot<Mode>(v, x[0], x[1]), acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float value = warp_sum(acc[c]);
        if (!lane) b.y[c * b.ycs + row] = b.alpha * value + (b.bias ? b.bias[row] : 0.0f);
    }
}

template<int NC, int NT, int Mode, int Unroll>
inline void launch(const BfJobs& jobs, int nj, cudaStream_t s) {
    constexpr int rows = NT / 32;
    static_assert(1280 % rows == 0 && 512 % rows == 0);
    const dim3 grid((1280 + (nj-1) * 512) / rows, 1);
    strata_ds4_launch(projection<NC, NT, Mode, Unroll>, grid, NT, 0, s, jobs);
}
// DS4_MI50_Q8_PROJ=1 for one column, 2 for two, 3 for both.
inline bool enabled(int nc) {
    static const int flags = [] {
        const char* v = std::getenv("DS4_MI50_Q8_PROJ");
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

inline bool eligible(const BfJobs& jobs, int nj, int n, int nc) {
    if (nj < 2 || nj > 4 || n != 1280 || (nc != 1 && nc != 2)) return false;
    for (int j = 0; j < nj; ++j) {
        const BfJob& a = jobs.j[j];
        if (a.n != (j ? 512 : 1280) || a.k != 5120 || a.ld != kStride || a.ncol != nc ||
            !a.w || !a.xq || !a.xd || !a.y || (((uintptr_t) a.w | (uintptr_t) a.xq) & 15u)) return false;
    }
    return true;
}

template<int NC>
inline void selected(const BfJobs& jobs, int nj, cudaStream_t s) {
    // Both MI50s favored this layout for the 1214 wq_a + wkv pair.
    // Stage coalesced loads and unroll the five 32-block iterations.
    launch<NC, 256, 2, 5>(jobs, nj, s);
}
}  // namespace mi50_q8

// Opt-in lossless tile layout for gfx906 wq_a (1280x5120) and wkv (512x5120) Q8_0 weights.
namespace mi50_q8v17r {
constexpr int K = 5120, L = 5440, TILE = 1088;
static_assert(K / 32 * 34 == L && TILE * 5 == L);

// 32 scales followed by two coalesced int4 planes, no padding, no new allocation.
// Output row pitch matches the original Q8_0 row, retaining row-based subviews.
inline bool pack(uint8_t* data, size_t bytes, int n, int k, size_t ld) {
    if (!data || (n != 1280 && n != 512) || k != K || ld != L || bytes != size_t(n) * L) return false;
    alignas(16) uint8_t tmp[TILE];
    for (size_t offset = 0; offset < bytes; offset += TILE) {
        uint8_t* p = data + offset;
        std::memcpy(tmp, p, TILE);
        for (int lane = 0; lane < 32; ++lane) {
            std::memcpy(p + lane * 2, tmp + 34 * lane, 2);
            std::memcpy(p + 64 + lane * 16, tmp + 34 * lane + 2, 16);
            std::memcpy(p + 576 + lane * 16, tmp + 34 * lane + 18, 16);
        }
    }
    return true;
}

// Opt-in via DS4_MI50_Q8V17R=1 on gfx906 wave64 only.
inline bool enabled() {
    static const bool flag = [] {
        const char* v = std::getenv("DS4_MI50_Q8V17R");
        return v && v[0] == '1' && !v[1];
    }();
    if (!flag) return false;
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

template<int NC, int NT, int RW, int U, bool Mixed>
__global__ void __launch_bounds__(NT) vector17r(BfJobs jobs) {
    const int first = blockIdx.x * (NT / 32) * RW;
    const int j = first < 1280 ? 0 : 1 + (first - 1280) / 512;
    const int row = first - (j ? 1280 + (j - 1) * 512 : 0) + (threadIdx.x >> 5) * RW;
    const int lane = threadIdx.x & 31;
    const BfJob& a = jobs.j[j];
    float acc[RW][NC] = {};
#pragma unroll U
    for (int step = 0; step < 5; step++) {
        int v[RW][8];
        float dw[RW];
#pragma unroll
        for (int r = 0; r < RW; r++) {
            const uint8_t* tile = (const uint8_t*) a.w + (row + r) * L + step * TILE;
            if (Mixed && j >= 2) {
                dw[r] = mi50_q8::unpack<1>((const uint32_t*) tile, lane, v[r]);
            } else {
                dw[r] = __half2float(__ushort_as_half(((const uint16_t*) tile)[lane]));
                const int4 lo = ((const int4*) (tile + 64))[lane];
                const int4 hi = ((const int4*) (tile + 576))[lane];
                v[r][0] = lo.x; v[r][1] = lo.y; v[r][2] = lo.z; v[r][3] = lo.w;
                v[r][4] = hi.x; v[r][5] = hi.y; v[r][6] = hi.z; v[r][7] = hi.w;
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) if (c < a.ncol) {
            int at = c * 160 + step * 32 + lane;
            const int4* x = (const int4*) (a.xq + at * 32);
            const int4 lo = x[0], hi = x[1];
            float dx = a.xd[at];
#pragma unroll
            for (int r = 0; r < RW; r++) {
                // All partial integer sums fit. Keep scale and float reduction order.
                int sum = mi50_q8::dot<4>(v[r], lo, hi);
                acc[r][c] = fmaf(dw[r] * dx, (float) sum, acc[r][c]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RW; r++) {
#pragma unroll
        for (int c = 0; c < NC; c++) if (c < a.ncol) {
            float val = warp_sum(acc[r][c]);
            if (!lane) a.y[c * a.ycs + row + r] = a.alpha * val + (a.bias ? a.bias[row + r] : 0.f);
        }
    }
}

// Generic reader for any non-standard job set containing kFmtQ8v17r matrices.
// Never falls back to the raw Q8_0 kernel for packed rows.
template<int NC>
__global__ void __launch_bounds__(kThreads) vector17r_generic(BfJobs jobs, unsigned packed_mask) {
    const BfJob& a = jobs.j[blockIdx.y];
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= a.n) return;
    const bool packed = (packed_mask & (1u << blockIdx.y)) != 0u;
    const int nb = a.k / 32;
    float acc[NC] = {};
    for (int b0 = 0; b0 < nb; b0 += 32) {
        const int nbk = min(32, nb - b0), kb = b0 + lane;
        if (lane >= nbk) continue;
        int v[8];
        float dw;
        if (packed) {
            const uint8_t* tile = (const uint8_t*) a.w + (size_t) row * L + (size_t) (b0 >> 5) * TILE;
            dw = __half2float(__ushort_as_half(((const uint16_t*) tile)[lane]));
            const int4 lo = ((const int4*) (tile + 64))[lane];
            const int4 hi = ((const int4*) (tile + 576))[lane];
            v[0] = lo.x; v[1] = lo.y; v[2] = lo.z; v[3] = lo.w;
            v[4] = hi.x; v[5] = hi.y; v[6] = hi.z; v[7] = hi.w;
        } else {
            dw = q8_words_g((const uint8_t*) a.w + (size_t) row * a.ld + (size_t) kb * kQ8Bytes, v);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) if (c < a.ncol) {
            const int at = c * nb + kb;
            const int4* x = (const int4*) (a.xq + (size_t) at * 32);
            const int4 lo = x[0], hi = x[1];
            acc[c] = fmaf(dw * a.xd[at], (float) mi50_q8::dot<4>(v, lo, hi), acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) if (c < a.ncol) {
        const float val = warp_sum(acc[c]);
        if (!lane) a.y[c * a.ycs + row] = a.alpha * val + (a.bias ? a.bias[row] : 0.f);
    }
}

inline bool eligible(const BfJobs& jobs, int nj, int n, unsigned packed_mask, int nc) {
    if (nj < 2 || nj > 4 || n != 1280 || packed_mask != 3u) return false;
    for (int j = 0; j < nj; ++j) {
        const BfJob& a = jobs.j[j];
        if (a.n != (j ? 512 : 1280) || a.k != K || a.ld != L || a.ncol < 1 || a.ncol > nc ||
            !a.w || !a.xq || !a.xd || !a.y || (((uintptr_t) a.w | (uintptr_t) a.xq) & 15u)) return false;
    }
    return true;
}

template<int NC, int NT, int RW, int U>
inline void launch_vec(const BfJobs& b, int nj, cudaStream_t s) {
    constexpr int per = NT / 32 * RW;
    static_assert(1280 % per == 0 && 512 % per == 0);
    const dim3 grid((unsigned) ((1280 + (nj - 1) * 512) / per), 1);
    if (nj == 2) strata_ds4_launch(vector17r<NC, NT, RW, U, false>, grid, NT, 0, s, b);
    else strata_ds4_launch(vector17r<NC, NT, RW, U, true>, grid, NT, 0, s, b);
}

template<int NC>
inline void launch_mv(const BfJobs& b, int nj, int max_n, unsigned packed_mask, cudaStream_t s) {
    if (eligible(b, nj, max_n, packed_mask, NC)) {
        if constexpr (NC == 1) {
            if (nj == 3) launch_vec<1, 256, 1, 5>(b, nj, s);
            else launch_vec<1, 64, 2, 5>(b, nj, s);
        } else if constexpr (NC == 2) {
            if (nj == 3) launch_vec<2, 128, 1, 5>(b, nj, s);
            else launch_vec<2, 64, 2, 5>(b, nj, s);
        } else if constexpr (NC == 4) {
            if (nj == 2) launch_vec<4, 128, 1, 1>(b, nj, s);
            else launch_vec<4, 64, 2, 5>(b, nj, s);
        } else if constexpr (NC == 8) {
            if (nj == 2) launch_vec<8, 128, 1, 1>(b, nj, s);
            else launch_vec<8, 128, 2, 1>(b, nj, s);
        } else {
            launch_vec<NC, 128, 2, 1>(b, nj, s);
        }
        return;
    }
    const dim3 grid((unsigned) ((max_n + kWarps - 1) / kWarps), (unsigned) nj);
    strata_ds4_launch(vector17r_generic<NC>, grid, kThreads, 0, s, b, packed_mask);
}

}  // namespace mi50_q8v17r
