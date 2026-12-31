// gfx906, 1214 DeepSeek. The incoming coefficients were produced by
// the previous sublayer. Their normalization and the 24 projections
// read the same hidden state and write disjoint buffers.
template<bool LastBlock>
__global__ void __launch_bounds__(1024) hc_decode_kernel(
        const float* __restrict__ h, const float* __restrict__ fn, float eps, float* mixes, unsigned* cnt,
        const float* __restrict__ scale, const float* __restrict__ base, int iters, float hc_eps,
        float* pre, float* post, float* comb, const float* __restrict__ prev,
        const float* __restrict__ norm, float* __restrict__ x) {
    constexpr int D = 5120, H = 4, M = 24;
    const int t = blockIdx.y, tid = threadIdx.x;
    h += (size_t) t * H * D;
    if (blockIdx.x == 0) {
        float r[5], ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            float a = 0.0f;
#pragma unroll
            for (int s = 0; s < H; ++s) a = __fmaf_rn(prev[t * 8 + s], h[s * D + tid + j * 1024], a);
            r[j] = a;
            ss = __fmaf_rn(a, a, ss);
        }
        const float inv = rsqrtf(block_sum(ss) / (float) D + eps);
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            const int i = tid + j * 1024;
            x[t * D + i] = r[j] * inv * norm[i];
        }
        return;
    }

    const int m = blockIdx.x - 1;
    const float* w = fn + (size_t) m * H * D;
    float acc = 0.0f, ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        const int k = (tid + 1024 * j) * 4;
        const float4 hv = *(const float4*) (h + k);
        const float4 wv = *(const float4*) (w + k);
        acc += hv.x * wv.x + hv.y * wv.y + hv.z * wv.z + hv.w * wv.w;
        ss += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
    }

    // Same pair of warp reductions as block_sum. Only lane zero of
    // the first logical warp consumes the results, so no broadcast.
    __shared__ float dots[32], squares[32];
    const int lane = tid & 31;
    acc = warp_sum(acc);
    ss = warp_sum(ss);
    if (!lane) {
        dots[tid >> 5] = acc;
        squares[tid >> 5] = ss;
    }
    __syncthreads();
    if (tid >= 32) return;
    acc = warp_sum(dots[lane]);
    ss = warp_sum(squares[lane]);
    if (lane == 0) mixes[t * 32 + m] = acc * rsqrtf(ss / (float) (H * D) + eps);

    if constexpr (LastBlock) {
        unsigned last = 0;
        if (!lane) {
            __threadfence();
            last = atomicAdd(cnt + t, 1u) == M - 1;
        }
        if (!__shfl_sync(0xffffffffu, last, 0)) return;
        __threadfence();
        __shared__ float smx[32];
        smx[lane] = lane < M ? *(const volatile float*) (mixes + t * 32 + lane) : 0.0f;
        __syncwarp();
        hc_split_body<true>(smx, t, lane, scale, base, H, iters, hc_eps, pre, post, comb);
        if (!lane) cnt[t] = 0;
    }
}
