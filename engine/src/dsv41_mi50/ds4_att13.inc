// Contiguous BF16 decode scratch. Preserve the reference's 64-row
// softmax tiles, 32-lane reductions and ordered value accumulation.
namespace mi50_att13 {
__device__ __forceinline__ float sum(float v) {
    v += hc_xor<16, true>(v);
    v += hc_xor<8, true>(v);
    v += hc_xor<4, true>(v);
    v += hc_xor<2, true>(v);
    return v + hc_xor<1, true>(v);
}

template<int Group, int DotBatch>
__global__ void __launch_bounds__(256) attention(
        const float* __restrict__ q, const uint16_t* __restrict__ window,
        const uint16_t* __restrict__ selected, int stride, AttnRows ar,
        const float* __restrict__ sink, float scale, float* __restrict__ out, int win_stride) {
    constexpr int D = 512, H = 64, V = 2, Warps = 8;
    static_assert(64 % Group == 0 && 64 % (Warps * DotBatch) == 0);
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
    const int nw = ar.nwin[t], total = nw + ar.nsel[t];
    const uint16_t* w = window + ((size_t) t * win_stride + ar.win0[t]) * D;
    const uint16_t* kv = selected + (size_t) t * stride * D;
    const float* query = q + (t * H + h) * D + lane * 16;
    float qs[16];
    __builtin_memcpy(qs, query, sizeof(qs));
    // Different buffers let the next dot products start while other
    // waves still read the previous probabilities.
    __shared__ float scores[64], prob[64], factor, divisor;
    float peak = -1.e30f, den = 0.f;
    float o[V] = {};
    for (int tile = 0; tile < total; tile += 64) {
        auto compute = [&](auto whole) {
            constexpr bool complete = decltype(whole)::value;
            const int nt = complete ? 64 : min(64, total - tile);
            // Full 64-row tiles usually lie entirely inside one buffer.
            const uint16_t* base = tile < nw ? w + tile * D : kv + (tile - nw) * D;
#pragma unroll 1
            for (int r = tid / 32; r < nt; r += Warps * DotBatch) {
                uint32_t data[DotBatch][8];
#pragma unroll
                for (int k = 0; k < DotBatch; ++k) {
                    const int j = tile + r + k * Warps;
                    if constexpr (complete) {
                        __builtin_memcpy(data[k], base + (r + k * Warps) * D + lane * 16, 32);
                    } else if (j < total) {
                        const uint16_t* row = j < nw ? w + j * D : kv + (j - nw) * D;
                        __builtin_memcpy(data[k], row + lane * 16, 32);
                    }
                }
#pragma unroll
                for (int k = 0; k < DotBatch; ++k) {
                    const int pos = r + k * Warps;
                    if (pos < nt) {
                        float dot = 0.f;
#pragma unroll
                        for (int x = 0; x < 8; ++x) {
                            dot = __fmaf_rn(qs[2*x], bf16f((uint16_t) data[k][x]), dot);
                            dot = __fmaf_rn(qs[2*x+1], bf16f((uint16_t) (data[k][x] >> 16)), dot);
                        }
                        dot = sum(dot);
                        if (lane == 0) scores[pos] = dot * scale;
                    }
                }
            }
            __syncthreads();
            if (tid < 32) {
                const float s0 = lane < nt ? scores[lane] : -INFINITY;
                const float s1 = lane + 32 < nt ? scores[lane + 32] : -INFINITY;
                const float m = fmaxf(peak, warp_max(fmaxf(s0, s1)));
                const float a = expf(s0 - m), b = expf(s1 - m);
                prob[lane] = a;
                prob[lane + 32] = b;
                const float adjust = expf(peak - m);
                den = __fmaf_rn(den, adjust, sum(a + b));
                peak = m;
                if (lane == 0) {
                    factor = adjust;
                    if (tile + 64 >= total) divisor = den + expf(sink[h] - peak);
                }
            }
            __syncthreads();
#pragma unroll
            for (int c = 0; c < V; ++c) o[c] *= factor;
#pragma unroll 1
            for (int r = 0; r < nt; r += Group) {
                uint32_t raw[Group];
#pragma unroll
                for (int j = 0; j < Group; ++j) {
                    const int ix = tile + r + j;
                    if constexpr (complete) {
                        __builtin_memcpy(raw + j, base + (r + j) * D + V * tid, sizeof(uint32_t));
                    } else if (ix < total) {
                        const uint16_t* row = ix < nw ? w + ix * D : kv + (ix - nw) * D;
                        __builtin_memcpy(raw + j, row + V * tid, sizeof(uint32_t));
                    }
                }
#pragma unroll
                for (int j = 0; j < Group; ++j) {
                    if (r + j < nt) {
                        const float p = prob[r + j];
                        o[0] = __fmaf_rn(p, bf16f((uint16_t) raw[j]), o[0]);
                        o[1] = __fmaf_rn(p, bf16f((uint16_t) (raw[j] >> 16)), o[1]);
                    }
                }
            }
        };
        if (tile + 64 <= nw || (tile >= nw && tile + 64 <= total)) compute(std::true_type{});
        else compute(std::false_type{});
    }
#pragma unroll
    for (int c = 0; c < V; ++c) out[(t * H + h) * D + V * tid + c] = o[c] / divisor;
}
}  // namespace mi50_att13
