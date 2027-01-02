// The gate has 384 rows. Share one 5120-float weight row across a
// two-token decode, keeping each lane's 160 FMAs in reference order.
template<int T, int NT, int Unroll>
__device__ __forceinline__ void mi50_gate_rows(int block,
        const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y) {
    constexpr int K = 5120, N = 384, Stride = 1024;
    static_assert((T == 1 || T == 2) && NT % 64 == 0 && N % (NT / 32) == 0);
    const int row = block * (NT / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const auto* w = reinterpret_cast<const float4*>(W + row * K);
    const auto* xv = reinterpret_cast<const float4*>(x);
    float acc[T] = {};
#pragma unroll Unroll
    for (int c = lane; c < K / 4; c += 32) {
        const float4 a = w[c];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 b = xv[t * (K / 4) + c];
            acc[t] = __fmaf_rn(a.x, b.x, acc[t]);
            acc[t] = __fmaf_rn(a.y, b.y, acc[t]);
            acc[t] = __fmaf_rn(a.z, b.z, acc[t]);
            acc[t] = __fmaf_rn(a.w, b.w, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
        v += hc_xor<16, true>(v);
        v += hc_xor<8, true>(v);
        v += hc_xor<4, true>(v);
        v += hc_xor<2, true>(v);
        v += hc_xor<1, true>(v);
        if (!lane) y[t * Stride + row] = v;
    }
}

template<int T, int NT, int Unroll>
__global__ void __launch_bounds__(NT) mi50_gate_decode(
        const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y) {
    mi50_gate_rows<T, NT, Unroll>(blockIdx.x, W, x, y);
}
