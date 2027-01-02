// Only called with T * 2304 values (nine full CTAs per token).
// Keep the gate clamp asymmetric and the same division as swiglu_kernel.
namespace swig17_detail {
__global__ void __launch_bounds__(256) kernel(const float* __restrict__ g, const float* __restrict__ u,
                                             float lim, float* __restrict__ h, woa17_detail::Out a) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float gv = g[i], uv = u[i];
    if (lim > 0.0f) {
        gv = fminf(gv, lim);
        uv = fminf(fmaxf(uv, -lim), lim);
    }
    const float y = gv / (1.0f + expf(-gv)) * uv;
    h[i] = y;
    woa17_detail::pack<true>(a, i, y);
}
}  // namespace swig17_detail

bool swig17_enabled(int id) {
    static const bool enabled = [] {
        const char* v = std::getenv("DS4_MI50_SWIG17");
        return v && !std::strcmp(v, "1") && !std::getenv("DS4_QUANT_SINGLE");
    }();
    if (!enabled || id < 0) return false;
    static thread_local int last = -1;
    static thread_local bool match = false;
    if (last != id) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, id) != cudaSuccess) return false;
        match = prop.warpSize == 64 && !std::strncmp(prop.gcnArchName, "gfx906", 6) &&
                (!prop.gcnArchName[6] || prop.gcnArchName[6] == ':');
        last = id;
    }
    return match;
}

bool swig17(int id, const float* g, const float* u, int t, float lim, float* h,
            int8_t* q, float* d, int16_t* sums, cudaStream_t s) {
    if (!g || !u || !h || h == g || h == u || !q || !d || !sums || (t != 1 && t != 2) ||
        !swig17_enabled(id)) return false;
    woa17_detail::Out a{q, d, sums};
    strata_ds4_launch(swig17_detail::kernel, 9 * t, 256, 0, s, g, u, lim, h, a);
    return true;
}
