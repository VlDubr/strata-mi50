// Reuse a decoded key across the 32 heads. A lane owns Items keys and
// Heads heads. Only per-row products are reordered. The 128 products
// within one dot and the 32 weighted sums retain their original order.
namespace mi50_index14 {
template<int Keys, int Items, bool Multi>
__global__ void __launch_bounds__(256) score_tile(const float* __restrict__ q, const float* __restrict__ w,
        const uint8_t* __restrict__ k, KvPtrs caches, int n, const int* __restrict__ cand,
        int cand_stride, int blk, Rows lim, float* __restrict__ out, long long out_stride) {
    constexpr int NT = 256, H = 32, D = 128, Width = Keys / Items, Heads = H * Width / NT, Tile = NT / Keys * 8;
    static_assert(H % Heads == 0 && NT % 64 == 0 && NT % Keys == 0 && Keys <= 128);
    static_assert(Tile <= D && D % Tile == 0 && Keys % Items == 0);
    const int tid = threadIdx.x, t = blockIdx.y, col = tid % Keys;
    const int i = blockIdx.x * Keys + col;
    const int gi = tid % Width, gh = tid / Width;
    const bool use_cand = cand && (!lim.use_cand_mask || ((lim.cand_mask >> t) & 1u));
    int ln, lk;
    rows_at(lim, t, ln, lk);
    const uint8_t* keys = Multi ? caches.ptr[t] : k;
    // A block belongs to one query. Entire out-of-range tiles and empty
    // conversations can return together without entering the LDS barriers.
    if (!keys || ln <= 0 || blockIdx.x * Keys >= (use_cand ? lk * blk : ln)) {
        if (tid < Keys && i < n) out[t * out_stride + i] = -INFINITY;
        return;
    }
    int p = i;
    if (use_cand) {
        if (i < n && i < lk * blk) p = cand[(size_t) t * cand_stride + i / blk] * blk + i % blk;
        else p = ln;
    }
    const bool valid = i < n && p < ln;
    const float* query = q + (size_t) t * (H * D);
    __shared__ float qs[H][D];
    __shared__ float weights[H];
    __shared__ float values[Tile][Keys];
    for (int j = tid; j < H * D / 4; j += NT)
        __builtin_memcpy(qs[j / 32] + (j % 32) * 4, query + 4 * j, 16);
    if (tid < H) weights[tid] = w[(size_t) t * 64 + tid];
    const uint8_t* row = keys + (size_t) (valid ? p : 0) * kv_row_bytes(kKvFp4p, D);
    uint32_t scales;
    __builtin_memcpy(&scales, row + 64, 4);
    float acc[Heads][Items] = {};
#pragma unroll 1
    for (int c = 0; c < D; c += Tile) {
        const int offset = 8 * (tid / Keys);
        uint32_t bits;
        __builtin_memcpy(&bits, row + (c + offset) / 2, 4);
        const float m = ue8m0_val((scales >> (8 * ((c + offset) / 32))) & 255u);
        if (c) __syncthreads();
#pragma unroll
        for (int j = 0; j < 8; ++j)
            values[offset + j][col] = e2m1_val14(bits >> (4 * j)) * 16384.0f * m;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < Tile; ++j) {
#pragma unroll
            for (int h = 0; h < Heads; ++h) {
                const float v = qs[gh * Heads + h][c + j];
#pragma unroll
                for (int a = 0; a < Items; ++a)
                    acc[h][a] = __fmaf_rn(v, values[j][gi + a * Width], acc[h][a]);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
#pragma unroll
        for (int a = 0; a < Items; ++a) qs[gh * Heads + h][gi + a * Width] = acc[h][a];
    }
    __syncthreads();
    if (tid >= Keys || i >= n) return;
    float sum = 0.f;
#pragma unroll
    for (int h = 0; h < H; ++h) sum = __fmaf_rn(fmaxf(qs[h][col], 0.f), weights[h], sum);
    out[t * out_stride + i] = valid ? sum : -INFINITY;
}

// The front-loaded pass inspects 11+11+10 bits of the same ordinal.
// Loop positions remain 22, 11, 0 so the regular Wide path stays unchanged.
__device__ __forceinline__ int decix17_shift(int pos) { return pos ? pos - 1 : 0; }
__device__ __forceinline__ unsigned decix17_mask(int pos) { return pos ? 2047u : 1023u; }

// Each logical warp covers 256 bins in descending groups of eight.
// Its inclusive scan identifies the single group containing the kth
// key. Only that lane needs to inspect its eight private bins again.
template<int Strip, int Full, int Span = 0, bool Merge = false, bool Wide = false, bool Front = false>
__device__ __forceinline__ void select(const float* __restrict__ scores, long long stride, Rows r,
        const int* __restrict__ cand, int cand_stride, int blk, int* __restrict__ out, int out_stride,
        float* tmp, int pitch) {
    constexpr int NT = 1024;
    // Wide processes 10+11+11 bits. Group eight adjacent bins before
    // running the same rank scan, then refine only the winning group.
    constexpr int Step = Wide ? 11 : 8, Bins = Wide ? 2048 : 256;
    constexpr unsigned Mask = Bins - 1;
    __shared__ unsigned hist[Bins];
    __shared__ unsigned groups[Wide ? 256 : 1];
    __shared__ uint32_t prefix_s;
    __shared__ int remaining_s;
    __shared__ int singleton_s;
    const int tid = threadIdx.x, t = Span ? blockIdx.y : blockIdx.x, lane = tid & 31, wid = tid / 32;
    int n, k;
    rows_at(r, t, n, k);
    if (n <= 0 || k <= 0) return;
    const float* vals = scores + t * stride;
    out += (size_t) t * out_stride;
    float* idx = nullptr;
    const int offset = blockIdx.x * Span;
    const int original = n;
    if constexpr (Span) {
        tmp += 2 * t * pitch;
        idx = tmp + pitch;
        if constexpr (Merge) {
            vals = tmp;
            n = n / Span * k + min(n % Span, k);
        } else {
            n = min(n - offset, Span);
            if (n <= 0) return;
            vals += offset;
            tmp += blockIdx.x * k;
            idx += blockIdx.x * k;
        }
    }
    const bool use_cand = cand && (!r.use_cand_mask || ((r.cand_mask >> t) & 1u));
    const int* cd = use_cand ? cand + (size_t) t * cand_stride : nullptr;
    // If just one partition was reduced, we still need the strictly-greater list before ties.
    if (k >= n && (!Merge || k >= original)) {
        for (int i = tid; i < n; i += NT) {
            if constexpr (!Span || Merge) {
                const int p = Merge ? (int) __float_as_uint(idx[i]) : i;
                out[i] = cd ? cd[p / blk] * blk + p % blk : p;
            } else {
                tmp[i] = vals[i];
                idx[i] = __uint_as_float(offset + i);
            }
        }
        return;
    }
    // 8 partitions of 4096 or 16 of 8192, k<=512. The merge
    // also fits in one strip, even when both rows use all partitions.
    static_assert(!Front || (Wide && (Span == 4096 || Span == 8192) &&
                             Full == Strip && NT * Strip == Span));
    unsigned keys[Front ? Full : 1];
    if constexpr (Front) {
#pragma unroll
        for (int j = 0; j < Full; ++j) {
            const int i = tid + j * NT;
            keys[j] = i < n ? ord_key(vals[i]) : 0u;
        }
    }
    unsigned mask = 0, prefix = 0;
    int remaining = k;
#pragma unroll 1
    for (int pos = Wide ? 22 : 24; pos >= 0; pos -= Step) {
        const int shift = Front ? decix17_shift(pos) : pos;
        const unsigned digits = Front ? decix17_mask(pos) : Mask;
        for (int b = tid; b < Bins; b += NT) hist[b] = 0u;
        __syncthreads();
        if constexpr (Front) {
#pragma unroll
            for (int j = 0; j < Full; ++j) {
                const unsigned v = keys[j];
                if (tid + j * NT < n && (v & mask) == prefix)
                    atomicAdd(&hist[(v >> shift) & digits], 1u);
            }
        } else for (int start = tid; start < n; start += NT * Full) {
#pragma unroll
            for (int j = 0; j < Full; ++j) {
                const int i = start + j * NT;
                if (i < n) {
                    const unsigned v = ord_key(vals[i]);
                    if ((v & mask) == prefix) atomicAdd(&hist[(v >> shift) & Mask], 1u);
                }
            }
        }
        __syncthreads();
        if constexpr (Wide) {
            if (tid < 256) {
                unsigned count = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) count += hist[tid * 8 + j];
                groups[tid] = count;
            }
            __syncthreads();
        }
        if (tid < 32) {
            int bin[8], total = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                bin[j] = (Wide ? groups : hist)[255 - lane * 8 - j];
                total += bin[j];
            }
            int sum = total;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                int prev = __shfl_up_sync(0xffffffffu, sum, d);
                if (lane >= d) sum += prev;
            }
            if (sum >= remaining && sum - total < remaining) {
                int rank = remaining - (sum - total), digit = 255 - lane * 8;
#pragma unroll
                for (int j = 0; j < 7; ++j) {
                    if (rank > bin[j]) {
                        rank -= bin[j];
                        --digit;
                    } else break;
                }
                if constexpr (Wide) {
                    digit = digit * 8 + 7;
#pragma unroll
                    for (int j = 0; j < 7; ++j) {
                        const int count = hist[digit];
                        if (rank <= count) break;
                        rank -= count;
                        --digit;
                    }
                }
                prefix_s = prefix | ((unsigned) digit << shift);
                remaining_s = rank;
                if constexpr (Front) singleton_s = hist[digit] == 1;
            }
        }
        __syncthreads();
        mask |= digits << shift;
        prefix = prefix_s;
        remaining = remaining_s;
        // A singleton prefix fixes the kth item. Masking the cached
        // ordinals below gives exactly one tie, with unchanged order.
        if constexpr (Front) {
            if (singleton_s) break;
        }
    }
    // Preserve the original two lists: strictly greater values in
    // position order, then the earliest remaining ties in that order.
    constexpr int NB = NT / 32;
    static_assert(Strip * NT <= 32768);
    __shared__ unsigned counts[Strip][NB];
    __shared__ unsigned batch;
    const unsigned below = (1u << lane) - 1u;
    int gt0 = 0, eq0 = 0;
    for (int start = 0; start < n; start += NT * Strip) {
        unsigned bg[Strip], be[Strip];
#pragma unroll
        for (int a = 0; a < Strip; ++a) {
            const int i = start + tid + a * NT;
            const unsigned u = Front ? (keys[a] & mask) : (i < n ? ord_key(vals[i]) : 0u);
            bg[a] = __ballot_sync(0xffffffffu, i < n && u > prefix);
            be[a] = __ballot_sync(0xffffffffu, i < n && u == prefix);
            if (!lane) counts[a][wid] = __popc(bg[a]) | ((unsigned) __popc(be[a]) << 16);
        }
        __syncthreads();
        if (wid == 0) {
            // Sum several globally contiguous strips per workgroup.
            // At most NT * Strip records enter either half of the sum.
            unsigned own[Strip], sum[Strip];
#pragma unroll
            for (int a = 0; a < Strip; ++a) sum[a] = own[a] = lane < NB ? counts[a][lane] : 0u;
#pragma unroll
            for (int d = 1; d < NB; d *= 2) {
#pragma unroll
                for (int a = 0; a < Strip; ++a) {
                    const unsigned prev = __shfl_up_sync(0xffffffffu, sum[a], d);
                    if (lane >= d) sum[a] += prev;
                }
            }
            unsigned base = 0;
#pragma unroll
            for (int a = 0; a < Strip; ++a) {
                if (lane < NB) counts[a][lane] = base + sum[a] - own[a];
                base += __shfl_sync(0xffffffffu, sum[a], NB-1, 32);
            }
            if (!lane) batch = base;
        }
        __syncthreads();
#pragma unroll
        for (int a = 0; a < Strip; ++a) {
            const int i = start + tid + a * NT;
            const unsigned prior = counts[a][wid];
            int slot = -1;
            if ((bg[a] >> lane) & 1u) slot = gt0 + (prior & 65535u) + __popc(bg[a] & below);
            if ((be[a] >> lane) & 1u) {
                const int rank = eq0 + (prior >> 16) + __popc(be[a] & below);
                if (rank < remaining) slot = k - remaining + rank;
            }
            if (slot >= 0) {
                if constexpr (!Span || Merge) {
                    const int p = Merge ? (int) __float_as_uint(idx[i]) : i;
                    out[slot] = cd ? cd[p / blk] * blk + p % blk : p;
                } else {
                    // Keep the local winners in source order. The final pass can then
                    // break ties and emit both lists exactly as in the unpartitioned row.
                    const int gp = gt0 + (prior & 65535u) + __popc(bg[a] & below);
                    const int ep = eq0 + (prior >> 16) + __popc(be[a] & below);
                    const int row = gp + min(ep, remaining);
                    tmp[row] = vals[i];
                    idx[row] = __uint_as_float(offset + i);
                }
            }
        }
        gt0 += batch & 65535u;
        eq0 += batch >> 16;
        __syncthreads();
        if (gt0 == k - remaining && eq0 >= remaining) break;
    }
}

template<int Strip, int Full>
__global__ void __launch_bounds__(1024) pick(const float* vals, long long stride, Rows r,
        const int* cand, int cand_stride, int blk, int* out, int out_stride) {
    select<Strip, Full>(vals, stride, r, cand, cand_stride, blk, out, out_stride, nullptr, 0);
}

// Keep two 1024-thread blocks resident during prefill (32 VGPR/lane).
__global__ void __launch_bounds__(1024, 8) pick_wide(const float* vals, long long stride, Rows r,
        const int* cand, int cand_stride, int blk, int* out, int out_stride) {
    select<2, 2, 0, false, true>(vals, stride, r, cand, cand_stride, blk, out, out_stride, nullptr, 0);
}

template<int Span, bool Merge, int Strip, bool Wide = false, bool Front = false>
__global__ void __launch_bounds__(1024) partition(const float* vals, long long stride, Rows r,
        const int* cand, int cand_stride, int blk, int* out, int out_stride, float* tmp, int pitch) {
    select<Strip, Strip, Span, Merge, Wide, Front>(vals, stride, r, cand, cand_stride, blk, out, out_stride, tmp, pitch);
}
}  // namespace mi50_index14
