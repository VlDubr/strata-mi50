#pragma once
// LDS-Q multi-head BF16 sparse prompt attention for MI50 (gfx906).
// Stages G heads of Q into bank-conflict-free LDS once per block so each
// KV row is loaded and BF16-unpacked once per G heads in both QK^T and PV.
// Every FMA, 32-lane butterfly sum, 64-row softmax tile and output division
// executes in the exact reference order of sparse_attn_packed_kernel / att14.
namespace mi50_att17 {

// Only lane 0 publishes each QK dot. After XOR 16 it needs lanes 0..7
// paired with 8..15, then lanes 0..3 paired with 4..7. The two gfx906
// row rotations produce exactly these operands, in the same order. Their
// other lanes are dead. Never use this for an all-lane result.
__device__ __forceinline__ float dot_lane0(float v) {
#if defined(__gfx906__)
    v += hc_xor<16, true>(v);
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 15, 15, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x12c, 15, 15, false));
    v += hc_xor<2, true>(v);
    return v + hc_xor<1, true>(v);
#else
    return mi50_att13::sum(v);
#endif
}

__device__ __forceinline__ float max32(float v) {
    v = fmaxf(v, hc_xor<16, true>(v));
    v = fmaxf(v, hc_xor<8, true>(v));
    v = fmaxf(v, hc_xor<4, true>(v));
    v = fmaxf(v, hc_xor<2, true>(v));
    return fmaxf(v, hc_xor<1, true>(v));
}

// In each selected row put the first eight BF16s of every 16-column
// QK lane together, then the second eight. Index in pairs of BF16s.
__device__ __forceinline__ int plane_pair(int e) {
    return ((e >> 2) & 1) * 128 + (e >> 3) * 4 + (e & 3);
}

// Exactly 32 blocks of 16 rows per query. Never use on a partial selection.
__global__ void __launch_bounds__(256) unpack_planes(const uint8_t* __restrict__ ckv,
        const int* __restrict__ sel, uint16_t* __restrict__ dst) {
    const int part = threadIdx.x & 15;
    const int row = blockIdx.y * 512 + blockIdx.x * 16 + (threadIdx.x >> 4);
    uint4 data[4];
    unpack32(ckv + (size_t) sel[row] * kv_row_bytes(kKvFp4, 512), part, data);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        __builtin_memcpy(dst + (size_t) row * 512 + 2 * plane_pair(part * 16 + i * 4), data + i, 16);
}

template<int Mode, int G = 4, int Threads = 256, int BK = 2, int PvGroup = 4, bool Fast = false, bool Planes = false>
__global__ void __launch_bounds__(Threads) prompt(
        const float* __restrict__ q, const uint16_t* __restrict__ window,
        const uint16_t* __restrict__ selected, int stride, AttnRows ar,
        const float* __restrict__ sink, float scale, float* __restrict__ out) {
    constexpr int D = 512, H = 64;
    constexpr int W = Threads / 32;
    constexpr int V = D / Threads;
    constexpr int HeadsPerPass = Threads / 128;
    static_assert(Mode == 0 || Mode == 1 || Mode == 2);
    static_assert(!Planes || Fast);
    static_assert(!Fast || (Mode == 2 && G == 4 && Threads == 256 && BK == 2 && PvGroup == (Planes ? 16 : 8)));
    static_assert(H % G == 0 && G >= 4 && (G % 4 == 0));
    static_assert(Threads == 256 || Threads == 512);
    static_assert(G <= W && G % HeadsPerPass == 0);
    static_assert(64 % (W * BK) == 0 && 64 % PvGroup == 0);

    const int hb = blockIdx.x * G, t = blockIdx.y, tid = threadIdx.x;
    const int lane = tid & 31, wp = tid >> 5;
    const int nw = Mode != 0 ? 128 : ar.nwin[t];
    const int total = Mode == 2 ? 640 : Mode == 1 ? 128 : nw + ar.nsel[t];
    const uint16_t* w = window + (size_t) (Mode != 0 ? t : ar.win0[t]) * D;
    const uint16_t* kv = (Mode == 1 || !selected) ? nullptr
                       : selected + (size_t) t * (Mode == 2 ? 512 : stride) * D;

    // Bank-conflict-free LDS layout for Q: q_s[h][q4][lane] holds
    // Q[hb + h][lane * 16 + q4 * 4 + (0..3)] so ds_read_b128 across
    // lane = 0..31 accesses all 32 banks with zero conflicts.
    __shared__ __align__(16) float4 q_s[G][4][32];
    __shared__ float scores[G][64];
    __shared__ __align__(16) float prob[64][G];
    __shared__ float factor[G], divisor[G];

    const int qh0 = tid >> 7;
    const int qd4 = tid & 127;
    const int qlane = qd4 >> 2;
    const int qq4_wr = qd4 & 3;
#pragma unroll
    for (int pass = 0; pass < G / HeadsPerPass; ++pass) {
        const int h_loc = pass * HeadsPerPass + qh0;
        float4 qtmp;
        __builtin_memcpy(&qtmp, q + ((size_t) t * H + hb + h_loc) * D + qd4 * 4, sizeof(qtmp));
        q_s[h_loc][qq4_wr][qlane] = qtmp;
    }
    __syncthreads();

    float peak = -1.e30f, den = 0.f;
    float o[G][V] = {};

#pragma unroll 1
    for (int tile = 0; tile < total; tile += 64) {
        auto compute = [&](auto whole, auto permuted) {
            constexpr bool complete = decltype(whole)::value;
            constexpr bool split = decltype(permuted)::value;
            constexpr int VL = 512 / Threads;
            const int nt = complete ? 64 : min(64, total - tile);
            const uint16_t* base = (Mode == 1 || tile < nw)
                                 ? w + (size_t) tile * D
                                 : kv + (size_t) (tile - nw) * D;

#pragma unroll 1
            for (int r = 0; r < nt; r += W * BK) {
                float dot[G][BK] = {};
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    uint32_t raw[BK][4];
#pragma unroll
                    for (int k = 0; k < BK; ++k) {
                        const int pos = r + (Planes ? wp * BK + k : k * W + wp);
                        if constexpr (complete) {
                            const int col = split ? half * 256 + lane * 8 : lane * 16 + half * 8;
                            __builtin_memcpy(raw[k], base + (size_t) pos * D + col, 16);
                        } else if (pos < nt) {
                            const int ix = tile + pos;
                            const uint16_t* row = ix < nw ? w + (size_t) ix * D : kv + (size_t) (ix - nw) * D;
                            __builtin_memcpy(raw[k], row + lane * 16 + half * 8, 16);
                        } else {
                            raw[k][0] = raw[k][1] = raw[k][2] = raw[k][3] = 0u;
                        }
                    }
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        float kv0[BK], kv1[BK], kv2[BK], kv3[BK];
#pragma unroll
                        for (int k = 0; k < BK; ++k) {
                            const uint32_t u0 = raw[k][2 * sub];
                            const uint32_t u1 = raw[k][2 * sub + 1];
                            kv0[k] = bf16f((uint16_t) u0);
                            kv1[k] = bf16f((uint16_t) (u0 >> 16));
                            kv2[k] = bf16f((uint16_t) u1);
                            kv3[k] = bf16f((uint16_t) (u1 >> 16));
                        }
                        const int qq4 = half * 2 + sub;
#pragma unroll
                        for (int h = 0; h < G; ++h) {
                            const float4 qv = q_s[h][qq4][lane];
#pragma unroll
                            for (int k = 0; k < BK; ++k) {
                                dot[h][k] = __fmaf_rn(qv.x, kv0[k], dot[h][k]);
                                dot[h][k] = __fmaf_rn(qv.y, kv1[k], dot[h][k]);
                                dot[h][k] = __fmaf_rn(qv.z, kv2[k], dot[h][k]);
                                dot[h][k] = __fmaf_rn(qv.w, kv3[k], dot[h][k]);
                            }
                        }
                    }
                }
#pragma unroll
                for (int k = 0; k < BK; ++k) {
                    const int pos = r + (Planes ? wp * BK + k : k * W + wp);
                    if (complete || pos < nt) {
#pragma unroll
                        for (int h = 0; h < G; ++h) {
                            const float v = Fast ? dot_lane0(dot[h][k]) : mi50_att13::sum(dot[h][k]);
                            if (lane == 0) scores[h][pos] = v * scale;
                        }
                    }
                }
            }
            __syncthreads();

            if (wp < G) {
                const float s0 = lane < nt ? scores[wp][lane] : -INFINITY;
                const float s1 = lane + 32 < nt ? scores[wp][lane + 32] : -INFINITY;
                const float local = fmaxf(s0, s1);
                const float m = fmaxf(peak, Fast ? max32(local) : warp_max(local));
                const float a = expf(s0 - m), b = expf(s1 - m);
                prob[lane][wp] = a;
                prob[lane + 32][wp] = b;
                const float adjust = expf(peak - m);
                den = __fmaf_rn(den, adjust, mi50_att13::sum(a + b));
                peak = m;
                if (lane == 0) {
                    factor[wp] = adjust;
                    if (tile + 64 >= total) divisor[wp] = den + expf(sink[hb + wp] - peak);
                }
            }
            __syncthreads();

#pragma unroll
            for (int g = 0; g < G; ++g) {
#pragma unroll
                for (int v = 0; v < VL; ++v) o[g][v] *= factor[g];
            }
#pragma unroll 1
            for (int r = 0; r < nt; r += PvGroup) {
                if constexpr (VL == 1) {
                    uint16_t raw[PvGroup];
#pragma unroll
                    for (int j = 0; j < PvGroup; ++j) {
                        const int ix = tile + r + j;
                        if constexpr (complete) {
                            raw[j] = base[(size_t) (r + j) * D + tid];
                        } else if (ix < total) {
                            const uint16_t* row = ix < nw ? w + (size_t) ix * D : kv + (size_t) (ix - nw) * D;
                            raw[j] = row[tid];
                        }
                    }
#pragma unroll
                    for (int j = 0; j < PvGroup; ++j) {
                        if (complete || r + j < nt) {
                            const float val = bf16f(raw[j]);
#pragma unroll
                            for (int qg = 0; qg < G / 4; ++qg) {
                                float4 p;
                                __builtin_memcpy(&p, &prob[r + j][4 * qg], sizeof(p));
                                o[4 * qg + 0][0] = __fmaf_rn(p.x, val, o[4 * qg + 0][0]);
                                o[4 * qg + 1][0] = __fmaf_rn(p.y, val, o[4 * qg + 1][0]);
                                o[4 * qg + 2][0] = __fmaf_rn(p.z, val, o[4 * qg + 2][0]);
                                o[4 * qg + 3][0] = __fmaf_rn(p.w, val, o[4 * qg + 3][0]);
                            }
                        }
                    }
                } else {
                    uint32_t raw[PvGroup];
#pragma unroll
                    for (int j = 0; j < PvGroup; ++j) {
                        const int ix = tile + r + j;
                        if constexpr (complete) {
                            const int col = split ? plane_pair(tid) : tid;
                            __builtin_memcpy(raw + j, base + (size_t) (r + j) * D + 2 * col, sizeof(uint32_t));
                        } else if (ix < total) {
                            const uint16_t* row = ix < nw ? w + (size_t) ix * D : kv + (size_t) (ix - nw) * D;
                            __builtin_memcpy(raw + j, row + 2 * tid, sizeof(uint32_t));
                        }
                    }
#pragma unroll
                    for (int j = 0; j < PvGroup; ++j) {
                        if (complete || r + j < nt) {
                            const float v0 = bf16f((uint16_t) raw[j]);
                            const float v1 = bf16f((uint16_t) (raw[j] >> 16));
#pragma unroll
                            for (int qg = 0; qg < G / 4; ++qg) {
                                float4 p;
                                __builtin_memcpy(&p, &prob[r + j][4 * qg], sizeof(p));
                                o[4 * qg + 0][0] = __fmaf_rn(p.x, v0, o[4 * qg + 0][0]);
                                o[4 * qg + 0][1] = __fmaf_rn(p.x, v1, o[4 * qg + 0][1]);
                                o[4 * qg + 1][0] = __fmaf_rn(p.y, v0, o[4 * qg + 1][0]);
                                o[4 * qg + 1][1] = __fmaf_rn(p.y, v1, o[4 * qg + 1][1]);
                                o[4 * qg + 2][0] = __fmaf_rn(p.z, v0, o[4 * qg + 2][0]);
                                o[4 * qg + 2][1] = __fmaf_rn(p.z, v1, o[4 * qg + 2][1]);
                                o[4 * qg + 3][0] = __fmaf_rn(p.w, v0, o[4 * qg + 3][0]);
                                o[4 * qg + 3][1] = __fmaf_rn(p.w, v1, o[4 * qg + 3][1]);
                            }
                        }
                    }
                }
            }
        };

        if constexpr (Planes) {
            if (tile < 128) compute(std::true_type{}, std::false_type{});
            else compute(std::true_type{}, std::true_type{});
        } else if constexpr (Mode != 0) {
            compute(std::true_type{}, std::false_type{});
        } else if (tile + 64 <= nw || (tile >= nw && tile + 64 <= total)) {
            compute(std::true_type{}, std::false_type{});
        } else {
            compute(std::false_type{}, std::false_type{});
        }
    }

#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float div = divisor[g];
        float* dst = out + ((size_t) t * H + hb + g) * D + V * tid;
#pragma unroll
        for (int v = 0; v < V; ++v) dst[v] = o[g][v] / div;
    }
}

inline int batch_step(int T, int sm, int max_t) {
    const int cap = max_t < 16 ? max_t : 16;
    // On 60-CU MI50 with G=4 (16 blocks/query), 15 queries = 240 blocks = 4 blocks/CU
    // and unpack_sel = 32*15 = 480 = 8.00 blocks/CU (zero tail waves). Keep T == cap single-launch.
    if (sm == 60 && cap >= 15 && T > cap) return 15;
    return cap;
}

}  // namespace mi50_att17
