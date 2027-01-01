// BF16 sparse prompt attention. Stage each selected row once per query
// into the existing decode scratch. Each pair of heads shares key loads.
// A full 128+512 window can share values across two pairs and issue two
// key loads together. Both paths preserve the reference reduction order.
namespace mi50_att14 {
template<bool Full>
__global__ void __launch_bounds__(256) prompt(
        const float* __restrict__ q, const uint16_t* __restrict__ window,
        const uint16_t* __restrict__ selected, int stride, AttnRows ar,
        const float* __restrict__ sink, float scale, float* __restrict__ out) {
    constexpr int D = 512, H = 64, G = Full ? 4 : 2, Group = 4;
    constexpr int W = 16 / G, Batch = Full ? 2 : 1;   // 32-lane warps per pair, rows per warp
    const int hb = blockIdx.x * G, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
    const int wp = tid / 32, pair = Full ? wp / W : 0;
    const int nw = Full ? 128 : ar.nwin[t], total = Full ? 640 : nw + ar.nsel[t];
    const uint16_t* w = window + (Full ? t : ar.win0[t]) * D;
    const uint16_t* kv = Full ? selected + t * 512 * D : selected + (size_t) t * stride * D;
    const float* query = q + (t * H + hb + 2 * pair) * D + lane * 16;
    float qs[2][16];
#pragma unroll
    for (int j = 0; j < 2; ++j) __builtin_memcpy(qs[j], query + j * D, sizeof(qs[j]));
    // A workgroup barrier between successive tiles protects the last
    // value reads. The next score writes use a separate array.
    __shared__ float scores[G][64], prob[G][64], factor[G], divisor[G];
    float peak = -1.e30f, den = 0.f;
    float o[G][2] = {};
#pragma unroll 1
    for (int tile = 0; tile < total; tile += 64) {
        auto compute = [&](auto whole) {
            constexpr bool complete = decltype(whole)::value;
            const int nt = complete ? 64 : min(64, total - tile);
            const uint16_t* base = tile < nw ? w + tile * D : kv + (tile - nw) * D;
#pragma unroll 1
            for (int r = Full ? 0 : wp; r < nt; r += W * Batch) {
                uint32_t data[Batch][8];
#pragma unroll
                for (int k = 0; k < Batch; ++k) {
                    const int pos = Full ? r + k * W + wp % W : r;
                    const int ix = tile + pos;
                    if constexpr (complete) {
                        __builtin_memcpy(data[k], base + pos * D + lane * 16, sizeof(data[k]));
                    } else {
                        const uint16_t* row = ix < nw ? w + ix * D : kv + (ix - nw) * D;
                        __builtin_memcpy(data[k], row + lane * 16, sizeof(data[k]));
                    }
                }
#pragma unroll
                for (int k = 0; k < Batch; ++k) {
                    const int pos = Full ? r + k * W + wp % W : r;
                    float dot[2] = {};
#pragma unroll
                    for (int x = 0; x < 8; ++x) {
                        const float lo = bf16f((uint16_t) data[k][x]);
                        const float hi = bf16f((uint16_t) (data[k][x] >> 16));
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            dot[j] = __fmaf_rn(qs[j][2*x], lo, dot[j]);
                            dot[j] = __fmaf_rn(qs[j][2*x+1], hi, dot[j]);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float v = mi50_att13::sum(dot[j]);
                        if (lane == 0) scores[2 * pair + j][pos] = v * scale;
                    }
                }
            }
            __syncthreads();
            if (wp < G) {
                const float s0 = lane < nt ? scores[wp][lane] : -INFINITY;
                const float s1 = lane + 32 < nt ? scores[wp][lane + 32] : -INFINITY;
                const float m = fmaxf(peak, warp_max(fmaxf(s0, s1)));
                const float a = expf(s0 - m), b = expf(s1 - m);
                prob[wp][lane] = a;
                prob[wp][lane + 32] = b;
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
                o[g][0] *= factor[g];
                o[g][1] *= factor[g];
            }
#pragma unroll 1
            for (int r = 0; r < nt; r += Group) {
                uint32_t raw[Group];
#pragma unroll
                for (int j = 0; j < Group; ++j) {
                    const int ix = tile + r + j;
                    if constexpr (complete) {
                        __builtin_memcpy(raw + j, base + (r + j) * D + 2 * tid, sizeof(uint32_t));
                    } else if (ix < total) {
                        const uint16_t* row = ix < nw ? w + ix * D : kv + (ix - nw) * D;
                        __builtin_memcpy(raw + j, row + 2 * tid, sizeof(uint32_t));
                    }
                }
#pragma unroll
                for (int j = 0; j < Group; ++j) {
                    if (r + j < nt) {
                        const float v0 = bf16f((uint16_t) raw[j]);
                        const float v1 = bf16f((uint16_t) (raw[j] >> 16));
#pragma unroll
                        for (int g = 0; g < G; ++g) {
                            const float p = prob[g][r + j];
                            o[g][0] = __fmaf_rn(p, v0, o[g][0]);
                            o[g][1] = __fmaf_rn(p, v1, o[g][1]);
                        }
                    }
                }
            }
        };
        if (Full || tile + 64 <= nw || (tile >= nw && tile + 64 <= total)) compute(std::true_type{});
        else compute(std::false_type{});
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float* v = out + (t * H + hb + g) * D + 2 * tid;
        v[0] = o[g][0] / divisor[g];
        v[1] = o[g][1] / divisor[g];
    }
}

// Convert a prompt slab into a decode-sized window with absolute
// offsets into ext. Leave the original selection order intact.
inline int rows(AttnRows& dst, const AttnRows& src, int first, int n) {
    int most = 0;
    for (int i = 0; i < n; ++i) {
        const int row = src.t0 + first + i;
        const long long end = src.p0 + row + 1;
        const int nw = int(std::min<long long>(src.win, end));
        dst.win0[i] = src.win + row + 1 - nw;
        dst.nwin[i] = nw;
        dst.nsel[i] = src.R > 0 ? int(std::min<long long>(src.kcap, end / src.R)) : 0;
        most = std::max(most, dst.nsel[i]);
    }
    return most;
}
}  // namespace mi50_att14
