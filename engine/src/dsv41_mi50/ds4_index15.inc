// DS4 index queries after finish(quant=3) and packed keys use E2M1 with
// a power-of-two scale per group of 32 values. For each query group choose
// a power of two that puts its largest absolute value in [8, 16), then
// verify that every value survives conversion to an integer exactly.
// The bound is conservative for arbitrary inputs to index_score as well.
//
// On an accepted key the 128 F32 products are multiples of one power of
// two, with exponents spanning at most 9 bits. In units of the smallest
// product scale the sum of absolute values is <= 128*16*12*512 < 2^24.
// Every original FMA prefix and every regrouped sum is therefore exact.
// Scale limits keep the products and all nonzero sums normal and finite.
// The 32 weighted ReLU operations always run in the original order.
namespace mi50_index15 {
__device__ __forceinline__ int unpack(unsigned n) {
    // Select four E2M1 nibbles (each doubled to get signed integers).
    const unsigned lane = n & 0x07070707u;
    const unsigned pos = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, lane);
    const unsigned neg = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, lane);
    return (int) __builtin_amdgcn_perm(neg, pos, 0x03020100u | ((n & 0x08080808u) >> 1));
}

template<bool Multi, bool Check = false>
__global__ void __launch_bounds__(256) score_tile(const float* __restrict__ q, const float* __restrict__ w,
        const uint8_t* __restrict__ k, KvPtrs caches, int n, const int* __restrict__ cand,
        int cand_stride, int blk, Rows lim, float* __restrict__ out, long long out_stride,
        const float* reference, unsigned* stats) {
    constexpr int H = 32, D = 128, NT = 256;
    const int tid = threadIdx.x, t = blockIdx.y, i = blockIdx.x * NT + tid;
    if constexpr (Check)
        if (i < n && __float_as_uint(out[i]) != __float_as_uint(reference[i])) atomicAdd(stats + 2, 1u);
    int ln, lk;
    rows_at(lim, t, ln, lk);
    const bool use_cand = cand && (!lim.use_cand_mask || ((lim.cand_mask >> t) & 1u));
    const uint8_t* keys = Multi ? caches.ptr[t] : k;
    if (!keys || ln <= 0 || blockIdx.x * NT >= (use_cand ? lk * blk : ln)) {
        if (!Check && i < n) out[t * out_stride + i] = -INFINITY;
        return;
    }
    int p = i;
    if (use_cand)
        p = i < n && i < lk * blk ? cand[(size_t) t * cand_stride + i / blk] * blk + i % blk : ln;
    const bool valid = i < n && p < ln;
    const uint8_t* row = keys + (size_t) (valid ? p : 0) * kv_row_bytes(kKvFp4p, D);
    const float* query = q + (size_t) t * (H * D);

    __shared__ __align__(16) int qp[H][D / 4];
    __shared__ __align__(16) float scales[H][4];
    __shared__ float weights[H];
    __shared__ unsigned span;
    if (!tid) span = 0;
    if (tid < H) weights[tid] = w[(size_t) t * 64 + tid];
    uint32_t kb;
    __builtin_memcpy(&kb, row + 64, 4);

    // Eight adjacent lanes cover one head, two lanes per scale group.
    float qv[16];
    __builtin_memcpy(qv, query + 16 * tid, 64);
    unsigned vmax = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) vmax = max(vmax, __float_as_uint(qv[j]) & 0x7fffffffu);
    vmax = max(vmax, __shfl_xor_sync(0xffffffffu, vmax, 1));
    int exp = int(vmax >> 23) - 3;
    const bool bad = vmax && (exp < 90 || exp > 164);
    if (bad || !vmax) exp = 127;
    const float inv = __uint_as_float((254 - exp) << 23), scale = __uint_as_float(exp << 23);
    unsigned mismatch = 0, packed[4] = {};
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        // 1.5 * 2^23 has a unit ULP and low byte zero. No conversion of
        // a potentially non-finite query to int, even on the fallback.
        const float u = __fmaf_rn(qv[j], inv, 12582912.f);
        const float restored = (u - 12582912.f) * scale;
        mismatch |= (__float_as_uint(restored) ^ __float_as_uint(qv[j])) & 0x7fffffffu;
        // Match the low and high nibbles of four consecutive key bytes.
        packed[(j & 1) + 2 * (j / 8)] |= (__float_as_uint(u) & 255u) << (8 * ((j & 7) / 2));
    }
    __builtin_memcpy(&qp[tid >> 3][4 * (tid & 7)], packed, 16);
    if (!(tid & 1)) scales[tid >> 3][(tid >> 1) & 3] = scale;
    unsigned qmin = vmax ? exp : 255, qmax = vmax ? exp : 0;
#pragma unroll
    for (int d = 2; d <= 4; d *= 2) {
        qmin = min(qmin, __shfl_xor_sync(0xffffffffu, qmin, d));
        qmax = max(qmax, __shfl_xor_sync(0xffffffffu, qmax, d));
    }
    // A scale byte of zero denotes an unwritten group with zero products.
    unsigned kmin = 255, kmax = 0;
    float ks[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const unsigned b = (kb >> (8 * g)) & 255u;
        ks[g] = ue8m0_val(b) * 0.5f;
        kmin = min(kmin, b ? b : 255u);
        kmax = max(kmax, b);
    }
    __syncthreads();
    unsigned bound = bad || mismatch ? 256u : qmax ? qmax - qmin : 0u;
#pragma unroll
    for (int d = 16; d; d >>= 1) bound = max(bound, __shfl_xor_sync(0xffffffffu, bound, d));
    if (!(tid & 31)) atomicMax(&span, bound);
    __syncthreads();
    if (!valid) {
        if (!Check && i < n) out[t * out_stride + i] = -INFINITY;
        return;
    }
    const bool fallback = kmax > 164 || kmin < 90 || span > 9 || (kmax && span + kmax - kmin > 9);
    if constexpr (Check) {
        atomicAdd(stats + int(fallback), 1u);
        return;
    }
    if (fallback) {
        // Recompute only affected keys in the original order. This also
        // covers non-E2M1 queries, NaNs, infinities and wide scale ranges.
        float acc[H] = {};
#pragma unroll 1
        for (int c = 0; c < D; c += 8) {
            uint32_t bits;
            __builtin_memcpy(&bits, row + c / 2, 4);
            const float m = ue8m0_val((kb >> (8 * (c / 32))) & 255u);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = e2m1_val14(bits >> (4 * j)) * 16384.0f * m;
#pragma unroll
                for (int h = 0; h < H; ++h) acc[h] = __fmaf_rn(query[h * D + c + j], v, acc[h]);
            }
        }
        float sum = 0.f;
#pragma unroll
        for (int h = 0; h < H; ++h) sum = __fmaf_rn(fmaxf(acc[h], 0.f), weights[h], sum);
        out[t * out_stride + i] = sum;
        return;
    }

    uint32_t raw[16];
    __builtin_memcpy(raw, row, 64);
    int key[32];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        key[2 * j] = unpack(raw[j]);
        key[2 * j + 1] = unpack(raw[j] >> 4);
    }
    float sum = 0.f;
#pragma unroll 1
    for (int h = 0; h < H; h += 2) {
        float dots[2] = {};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            int local[2] = {};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
#pragma unroll
                for (int r = 0; r < 2; ++r)
                    local[r] = __dp4a(qp[h + r][8 * g + j], key[8 * g + j], local[r]);
            }
#pragma unroll
            for (int r = 0; r < 2; ++r)
                dots[r] = __fmaf_rn(float(local[r]), scales[h + r][g] * ks[g], dots[r]);
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) sum = __fmaf_rn(fmaxf(dots[r], 0.f), weights[h + r], sum);
    }
    out[t * out_stride + i] = sum;
}

// Check one real query in each phase and class. Sample four windows
// including the oldest and newest keys. The first row can be shorter than
// the rest of the batch, or use a different candidate mask. Keep all
// sample scratch on the device so no malloc/free can wait on unrelated
// work such as another stream's pending inter-GPU flag.
struct Sample {
    float reference[2048];
    unsigned counts[3];
};
__device__ Sample samples[6];
inline std::atomic<bool> rejected{false};
inline std::atomic<unsigned> sampled{0};
template<bool Multi>
bool verify(const float* q, const float* w, const uint8_t* k, const KvPtrs& caches, int T, int n,
            const int* cand, int cand_stride, int blk, const Rows& lim, float* out, cudaStream_t s) {
    static const bool check = [] {
        const char* v = std::getenv("DS4_MI50_INDEX15_CHECK");
        return v && !std::strcmp(v, "1");
    }();
    if (!check) return false;
    const bool prefill = lim.gen != 0;
    const long long pos = prefill ? lim.p0 + 1 : (long long) lim.n[0] * lim.R;
    if (pos <= 98304 || lim.R <= 0) return false;
    const uint8_t* keys = Multi ? caches.ptr[0] : k;
    const bool shortlisted = cand && (!lim.use_cand_mask || (lim.cand_mask & 1u));
    const int row = prefill ? int(pos / lim.R) : lim.n[0];
    const int blocks = !shortlisted ? 0 : prefill ? std::min(lim.ccap, (row + blk - 1) / blk) : lim.k[0];
    const int width = std::min(n, shortlisted ? blocks * blk : row);
    if (!keys || width < 8192) return false;
    const int slot = (prefill ? 0 : 3) + (shortlisted ? 2 : lim.R == 2 ? 0 : 1);
    const unsigned bit = 1u << slot;
    if (sampled.load(std::memory_order_relaxed) & bit) return false;
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(s, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone) return false;
    if (sampled.fetch_or(bit, std::memory_order_relaxed) & bit) return false;
    void* device = nullptr;
    unsigned counts[3] = {};
    bool ok = hipGetSymbolAddress(&device, HIP_SYMBOL(samples)) == hipSuccess;
    if (ok) {
        auto* tmp = static_cast<Sample*>(device) + slot;
        ok = cudaMemsetAsync(tmp->counts, 0, sizeof(counts), s) == cudaSuccess;
        constexpr int m = 2048;
        for (int j = 0; j < 4 && ok; ++j) {
            int start = int((long long) (width - m) * j / 3);
            if (shortlisted) start -= start % blk;
            const int* cd = shortlisted ? cand + start / blk : nullptr;
            const uint8_t* base = shortlisted ? keys : keys + (size_t) start * kv_row_bytes(kKvFp4p, 128);
            Rows r{};
            r.n[0] = shortlisted ? row : row - start;
            r.k[0] = shortlisted ? blocks - start / blk : 0;
            strata_ds4_launch((mi50_index14::score_tile<128, 4, false>), dim3(m / 128, 1), 256, 0, s,
                              q, w, base, KvPtrs{}, m, cd, cand_stride, blk, r, tmp->reference, (long long) m);
            // Classify input keys and compare the actual production
            // output, including any -inf positions. Never rewrite it.
            strata_ds4_launch((score_tile<false, true>), dim3(m / 256, 1), 256, 0, s, q, w, base, KvPtrs{}, m, cd,
                              cand_stride, blk, r, out + start, (long long) m, tmp->reference, tmp->counts);
            ok = cudaGetLastError() == cudaSuccess;
        }
        // Only this stream must complete before we can choose to recompute
        // this batch. The regular path never queries or waits on a stream.
        ok = ok && cudaMemcpyAsync(counts, tmp->counts, sizeof(counts), cudaMemcpyDeviceToHost, s) == cudaSuccess &&
             cudaStreamSynchronize(s) == cudaSuccess;
    }
    const unsigned valid = counts[0] + counts[1];
    const bool fail = !ok || counts[2] != 0;
    if (!ok) (void) cudaGetLastError();
    if (fail) rejected.store(true, std::memory_order_relaxed);
    std::fprintf(stderr, "ds4 index15 check phase=%s pos=%lld R=%d T=%d keys=%d cand=%d validated=%d "
                         "fast=%u fallback=%u hit=%.3f%% mismatch=%u disabled=%d\n",
                 prefill ? "prefill" : "decode", pos, lim.R, T, width, int(shortlisted), int(ok), counts[0], counts[1],
                 valid ? 100.0 * counts[0] / valid : 0.0, counts[2], int(fail));
    return fail;
}
}  // namespace mi50_index15

namespace mi50_index15 {
__device__ __forceinline__ bool fallback_key(uint32_t kb, unsigned span, float* ks) {
    // A scale byte of zero denotes an unwritten group with zero products.
    unsigned kmin = 255, kmax = 0;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const unsigned b = (kb >> (8 * g)) & 255u;
        ks[g] = ue8m0_val(b) * 0.5f;
        kmin = min(kmin, b ? b : 255u);
        kmax = max(kmax, b);
    }
    return kmax > 164 || kmin < 90 || span > 9 || (kmax && span + kmax - kmin > 9);
}

__device__ __forceinline__ float original_score(const float* query, const float* weights, const uint8_t* row, uint32_t kb) {
    constexpr int H = 32, D = 128;
    // Recompute only affected keys in the original order. This also
    // covers non-E2M1 queries, NaNs, infinities and wide scale ranges.
    float acc[H] = {};
#pragma unroll 1
    for (int c = 0; c < D; c += 8) {
        uint32_t bits;
        __builtin_memcpy(&bits, row + c / 2, 4);
        const float m = ue8m0_val((kb >> (8 * (c / 32))) & 255u);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = e2m1_val14(bits >> (4 * j)) * 16384.0f * m;
#pragma unroll
            for (int h = 0; h < H; ++h) acc[h] = __fmaf_rn(query[h * D + c + j], v, acc[h]);
        }
    }
    float sum = 0.f;
#pragma unroll
    for (int h = 0; h < H; ++h) sum = __fmaf_rn(fmaxf(acc[h], 0.f), weights[h], sum);
    return sum;
}

// Do not merge this prefill kernel into score_tile. A shared loop for
// one or two keys changes the load scheduling of the single-key kernel
// and measurably slows down the original path on gfx906.
__global__ void __launch_bounds__(256, 2) score_tile16(const float* __restrict__ q, const float* __restrict__ w,
        const uint8_t* __restrict__ keys, int n, const int* __restrict__ cand,
        int cand_stride, int blk, Rows lim, float* __restrict__ out, long long out_stride) {
    constexpr int H = 32, D = 128, NT = 256, Keys = 2;
    // Long feeds reuse one query across two keys per lane. One head
    // at a time bounds register use, and both keys keep independent
    // scale guards, F32 fallbacks and ordered sums.
    const int tid = threadIdx.x, t = blockIdx.y, first = blockIdx.x * NT * Keys + tid;
    int ln, lk;
    rows_at(lim, t, ln, lk);
    const bool use_cand = cand && (!lim.use_cand_mask || ((lim.cand_mask >> t) & 1u));
    const int limit = use_cand ? lk * blk : ln;
    if (!keys || ln <= 0 || blockIdx.x * NT * Keys >= limit) {
#pragma unroll
        for (int a = 0; a < Keys; ++a) {
            const int i = first + a * NT;
            if (i < n) out[t * out_stride + i] = -INFINITY;
        }
        return;
    }
    const float* query = q + (size_t) t * (H * D);

    __shared__ __align__(16) int qp[H][D / 4];
    __shared__ __align__(16) float scales[H][4];
    __shared__ float weights[H];
    __shared__ unsigned span;
    if (!tid) span = 0;
    if (tid < H) weights[tid] = w[(size_t) t * 64 + tid];

    // Eight adjacent lanes cover one head, two lanes per scale group.
    float qv[16];
    __builtin_memcpy(qv, query + 16 * tid, 64);
    unsigned vmax = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) vmax = max(vmax, __float_as_uint(qv[j]) & 0x7fffffffu);
    vmax = max(vmax, __shfl_xor_sync(0xffffffffu, vmax, 1));
    int exp = int(vmax >> 23) - 3;
    const bool bad = vmax && (exp < 90 || exp > 164);
    if (bad || !vmax) exp = 127;
    const float inv = __uint_as_float((254 - exp) << 23), scale = __uint_as_float(exp << 23);
    unsigned mismatch = 0, packed[4] = {};
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        // 1.5 * 2^23 has a unit ULP and low byte zero. No conversion of
        // a potentially non-finite query to int, even on the fallback.
        const float u = __fmaf_rn(qv[j], inv, 12582912.f);
        const float restored = (u - 12582912.f) * scale;
        mismatch |= (__float_as_uint(restored) ^ __float_as_uint(qv[j])) & 0x7fffffffu;
        // Match the low and high nibbles of four consecutive key bytes.
        packed[(j & 1) + 2 * (j / 8)] |= (__float_as_uint(u) & 255u) << (8 * ((j & 7) / 2));
    }
    __builtin_memcpy(&qp[tid >> 3][4 * (tid & 7)], packed, 16);
    if (!(tid & 1)) scales[tid >> 3][(tid >> 1) & 3] = scale;
    unsigned qmin = vmax ? exp : 255, qmax = vmax ? exp : 0;
#pragma unroll
    for (int d = 2; d <= 4; d *= 2) {
        qmin = min(qmin, __shfl_xor_sync(0xffffffffu, qmin, d));
        qmax = max(qmax, __shfl_xor_sync(0xffffffffu, qmax, d));
    }
    __syncthreads();
    unsigned bound = bad || mismatch ? 256u : qmax ? qmax - qmin : 0u;
#pragma unroll
    for (int d = 16; d; d >>= 1) bound = max(bound, __shfl_xor_sync(0xffffffffu, bound, d));
    if (!(tid & 31)) atomicMax(&span, bound);
    __syncthreads();
    int key[Keys][32];
    float ks[Keys][4];
    bool exact[Keys];
#pragma unroll
    for (int a = 0; a < Keys; ++a) {
        const int i = first + a * NT;
        int p = i;
        if (use_cand)
            p = i < n && i < limit ? cand[(size_t) t * cand_stride + i / blk] * blk + i % blk : ln;
        const bool valid = i < n && p < ln;
        const uint8_t* row = keys + (size_t) (valid ? p : 0) * kv_row_bytes(kKvFp4p, D);
        uint32_t kb;
        __builtin_memcpy(&kb, row + 64, 4);
        const bool fallback = fallback_key(kb, span, ks[a]);
        if (valid && fallback) out[t * out_stride + i] = original_score(query, weights, row, kb);
        if (!valid && i < n) out[t * out_stride + i] = -INFINITY;
        exact[a] = valid && !fallback;
        uint32_t raw[16];
        __builtin_memcpy(raw, row, 64);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            key[a][2 * j] = unpack(raw[j]);
            key[a][2 * j + 1] = unpack(raw[j] >> 4);
        }
    }
    if (!exact[0] && !exact[1]) return;
    float sum[Keys] = {};
#pragma unroll 1
    for (int h = 0; h < H; ++h) {
        float dots[Keys] = {};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            int local[Keys] = {};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int q4 = qp[h][8 * g + j];
#pragma unroll
                for (int a = 0; a < Keys; ++a)
                    local[a] = __dp4a(q4, key[a][8 * g + j], local[a]);
            }
#pragma unroll
            for (int a = 0; a < Keys; ++a)
                dots[a] = __fmaf_rn(float(local[a]), scales[h][g] * ks[a][g], dots[a]);
        }
#pragma unroll
        for (int a = 0; a < Keys; ++a)
            sum[a] = __fmaf_rn(fmaxf(dots[a], 0.f), weights[h], sum[a]);
    }
#pragma unroll
    for (int a = 0; a < Keys; ++a)
        if (exact[a]) out[t * out_stride + first + a * NT] = sum[a];
}
}  // namespace mi50_index15
