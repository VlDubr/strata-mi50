// RMSNorm of the 1280-element low-rank query and its Q5_K GEMV input.
// Reuse the WO_A packer, independent of the WO_A runtime switch.
namespace qopt17_detail {
__global__ void __launch_bounds__(256) kernel(float* x, const float* norm, float eps, int len, woa17_detail::Out a) {
    const int start = blockIdx.x * 1280 + threadIdx.x;
    float val[5], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        val[j] = x[start + j * 256];
        // The dynamic finish loop rounds each lane's first square. In a
        // static loop contraction could swap the first two squares.
        ss = fmaf(val[j], val[j], ss);
    }
    const float inv = rsqrtf(block_sum(ss) / float(len) + eps);
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        const int i = start + j * 256;
        const float y = val[j] * inv * norm[threadIdx.x + j * 256];
        x[i] = y;  // the indexer still consumes d.qr later
        woa17_detail::pack<true>(a, i, y);
    }
}
}  // namespace qopt17_detail

bool qopt17_enabled(int id) {
    static const bool enabled = [] {
        const char* v = std::getenv("DS4_MI50_QOPT17");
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

bool qopt17(int id, float* x, int t, const Finish& f, int8_t* q, float* d, int16_t* sums, cudaStream_t s) {
    if (!x || !f.w || !q || !d || !sums || (t != 1 && t != 2) || f.rd || f.quant || f.dst || f.pdst ||
        f.use_pos_row || f.use_pdst_row || !qopt17_enabled(id)) return false;
    woa17_detail::Out a{q, d, sums};
    strata_ds4_launch(qopt17_detail::kernel, t, 256, 0, s, x, f.w, f.eps, 1280, a);
    return true;
}
