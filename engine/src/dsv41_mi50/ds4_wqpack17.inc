// Lossless gfx906 WQ_B layout for 32768 x 1280 Q5_K weights.
// Each tile spans a 256-column block across eight rows. Its 64 lanes
// consume one 32-weight sub-block each, with contiguous high and low bits.
// A complete group of five tiles has exactly the original eight-row size.
namespace mi50_wqpack17 {
struct alignas(16) Tile {
    uint4 header[8];
    uint32_t high[64];
    uint4 low[64];
};
static_assert(sizeof(Tile) == 8 * 176);

// One workgroup owns a full group of eight rows. Stage every byte in LDS
// before reusing the device allocation. No other group reads these rows.
__device__ __forceinline__ void emit(const uint4* src, Tile* dst, int tid) {
    const int block = tid >> 6, lane = tid & 63, row = lane >> 3, ib = lane & 7;
    const uint4* b = src + (row * 5 + block) * 11;
    if (ib == 0) dst[block].header[row] = b[0];
    const uint4 a = b[3 + (ib & 6)], c = b[4 + (ib & 6)];
    const uint32_t mask = 0x0f0f0f0fu;
    const int k = (ib & 1) * 4;
    uint4 lo;
    lo.x = ((a.x >> k) & mask) | (((c.x >> k) & mask) << 4);
    lo.y = ((a.y >> k) & mask) | (((c.y >> k) & mask) << 4);
    lo.z = ((a.z >> k) & mask) | (((c.z >> k) & mask) << 4);
    lo.w = ((a.w >> k) & mask) | (((c.w >> k) & mask) << 4);
    const uint32_t* hi = reinterpret_cast<const uint32_t*>(b + 1);
    uint32_t high = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) high |= ((hi[j] >> ib) & 0x01010101u) << j;
    dst[block].low[lane] = lo;
    dst[block].high[lane] = high;
}

__global__ void __launch_bounds__(320) repack(uint4* raw) {
    __shared__ uint4 buf[440];
    uint4* group = raw + blockIdx.x * 440;
    for (int i = threadIdx.x; i < 440; i += 320) buf[i] = group[i];
    __syncthreads();
    emit(buf, reinterpret_cast<Tile*>(group), threadIdx.x);
}

struct Reader {
    __device__ __forceinline__ static void read(const uint8_t* data, int row, int kb, Sub& s) {
        const Tile& tile = reinterpret_cast<const Tile*>(data)[(row >> 3) * 5 + (kb >> 3)];
        const int ib = kb & 7, lane = (row & 7) * 8 + ib;
        const uint4 hdr = tile.header[row & 7];
        const uint4 lo = tile.low[lane];
        const uint32_t hi = tile.high[lane];
        const int shift = 8 * (ib & 3);
        const uint32_t a = hdr.y >> shift, b = hdr.z >> shift, c = (hdr.w >> shift) & 255;
        const int sc = ib < 4 ? a & 63 : (c & 15) | ((a >> 2) & 48);
        const int mn = ib < 4 ? b & 63 : (c >> 4) | ((b >> 2) & 48);
        s.d = __half2float(__ushort_as_half((uint16_t) hdr.x));
        s.m0 = s.m1 = __half2float(__ushort_as_half((uint16_t) (hdr.x >> 16))) * (float) mn;
        s.s0 = s.s1 = sc;
        const uint32_t l[] = {lo.x, lo.y, lo.z, lo.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s.q[i] = (l[i] & 0x0f0f0f0fu) | ((hi << (4 - i)) & 0x10101010u);
            s.q[i + 4] = ((l[i] >> 4) & 0x0f0f0f0fu) | ((hi >> i) & 0x10101010u);
        }
    }
};

// Write four full rows per workgroup, including the last 128-row tile.
// Round the product and subtraction separately, as in dq_rows_kernel2.
template<bool BF16>
__global__ void __launch_bounds__(160) expand(const uint8_t* src, uint16_t* dst) {
    __shared__ uint4 sm[160 * 4];
    const int tid = threadIdx.x, row = (tid / 8) % 4;
    const int base = blockIdx.x * 4, kb = tid / 32 * 8 + (tid & 7);
    Sub s;
    Reader::read(src, base + row, kb, s);
    const float sc = __fmul_rn(s.d, (float) s.s0);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint16_t quant[8];
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int q = (uint32_t(s.q[2 * j + p / 4]) >> ((p & 3) * 8)) & 31;
            const float prod = __fmul_rn(sc, (float) q);
            float v;
#if defined(__gfx906__)
            asm volatile("v_sub_f32 %0, %1, %2" : "=v"(v) : "v"(prod), "v"(s.m0));
#else
            v = __fsub_rn(prod, s.m0);
#endif
            quant[p] = BF16 ? strata::ds4::bf16_rn(v) : __half_as_ushort(__float2half_rn(v));
        }
        uint4 val;
        __builtin_memcpy(&val, quant, sizeof(val));
        sm[(row * 40 + kb) * 4 + j] = val;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = j * 160 + tid;
        reinterpret_cast<uint4*>(dst)[base * 160 + i] = sm[i];
    }
}

inline bool mv(const Jobs& jobs, int count, int nc, cudaStream_t stream) {
    if (count != 1) return false;
    const auto& b = jobs.j[0];
    if (b.k != 1280 || b.n != 32768 || b.ld != 880 || nc < 1 || nc > 16 || b.ncol != nc ||
        (nc > 1 && b.ycs < 32768) ||
        !b.w || !b.xq || !b.xd || !b.xs || !b.y || (((uintptr_t) b.w | (uintptr_t) b.xq) & 15u)) return false;
    if (nc == 1) {
        strata_ds4_launch(mi50_sub8::q5<1, 1280, 64, true, true, Reader>, 4096, 64, 0, stream, jobs);
    } else if (nc == 2) {
        strata_ds4_launch(mi50_sub8::q5<2, 1280, 256, true, true, Reader>, 1024, 256, 0, stream, jobs);
    } else if (nc <= 4) {
        strata_ds4_launch(mv_kernel<kQ5_K, 4, Reader>, 4096, kThreads, 0, stream, jobs);
    } else if (nc <= 6) {
        strata_ds4_launch(mv_kernel<kQ5_K, 6, Reader>, 4096, kThreads, 0, stream, jobs);
    } else if (nc <= 8) {
        strata_ds4_launch(mv_kernel<kQ5_K, 8, Reader>, 4096, kThreads, 0, stream, jobs);
    } else {
        strata_ds4_launch(mv_kernel<kQ5_K, 16, Reader>, 4096, kThreads, 0, stream, jobs);
    }
    return true;
}
}  // namespace mi50_wqpack17
