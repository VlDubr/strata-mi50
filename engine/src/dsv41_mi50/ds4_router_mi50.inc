// One logical warp owns a rectangle of router scores. Each lane visits
// its original 40 float4 values in order. Only input loads are shared.
// The caller checks n=384, k=5120, ldy=1024, T>0 and float4 alignment.
template<int Rows, int Tokens, int Threads, bool TokenX>
__global__ void __launch_bounds__(Threads) mi50_router_kernel(const float* __restrict__ W,
                                                              const float* __restrict__ x, int T,
                                                              float* __restrict__ y) {
    constexpr int vecs = 5120 / 4, warps = Threads / 32;
    static_assert(Threads % 64 == 0 && 384 % (warps * Rows) == 0);
    const int lane = threadIdx.x & 31;
    const int row = (TokenX ? blockIdx.y : blockIdx.x) * (warps * Rows) + (threadIdx.x >> 5);
    const int t0 = (TokenX ? blockIdx.x : blockIdx.y) * Tokens;
    const float4* w = reinterpret_cast<const float4*>(W) + row * vecs;
    const float4* in = reinterpret_cast<const float4*>(x);
    int src[Tokens];
#pragma unroll
    for (int j = 0; j < Tokens; ++j) src[j] = (t0 + j < T ? t0 + j : T - 1) * vecs;
    float acc[Rows][Tokens] = {};
#pragma unroll 1
    for (int c = lane; c < vecs; c += 32) {
        float4 a[Rows];
#pragma unroll
        for (int i = 0; i < Rows; ++i) a[i] = w[i * warps * vecs + c];
#pragma unroll
        for (int j = 0; j < Tokens; ++j) {
            const float4 b = in[src[j] + c];
#pragma unroll
            for (int i = 0; i < Rows; ++i) {
                float& v = acc[i][j];
                v = fmaf(a[i].x, b.x, v);
                v = fmaf(a[i].y, b.y, v);
                v = fmaf(a[i].z, b.z, v);
                v = fmaf(a[i].w, b.w, v);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < Rows; ++i)
#pragma unroll
        for (int j = 0; j < Tokens; ++j) {
            const float v = warp_sum(acc[i][j]);
            if (!lane && t0 + j < T) y[(t0 + j) * 1024 + row + i * warps] = v;
        }
}

template<int Rows, int Tokens, int Threads, bool TokenX>
static void mi50_router(const float* W, const float* x, int T, float* y, cudaStream_t s) {
    constexpr int rows = 384 / (Rows * (Threads / 32));
    const int tiles = (T + Tokens - 1) / Tokens;
    const dim3 grid(TokenX ? tiles : rows, TokenX ? rows : tiles);
    strata_ds4_launch(mi50_router_kernel<Rows, Tokens, Threads, TokenX>, grid, Threads, 0, s, W, x, T, y);
}
