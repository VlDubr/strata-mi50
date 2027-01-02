// Only the rotary slice is live in this in-place Q finish. Each pair
// stays in one logical warp, including at the boundary between heads.
namespace {
__global__ void __launch_bounds__(256) qslice17_kernel(float* __restrict__ x, const float* freq, int pos, int rd) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int h = idx / rd, j = idx - h * rd;
    float* dest = x + h * 512 + 512 - rd + j;
    const float v = *dest, other = __shfl_xor_sync(0xffffffffu, v, 1);
    const float ang = (float) (pos + h / 64) * freq[j >> 1];
    const float c = cosf(ang), sn = sinf(ang);
    *dest = (j & 1) ? other * sn + v * c : v * c - other * sn;
}
}  // namespace

bool qslice17_enabled(int id) {
    static const bool enabled = [] {
        const char* v = std::getenv("DS4_MI50_QSLICE17");
        return v && !std::strcmp(v, "1");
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

bool qslice17(int id, float* x, int na, const Finish& f, cudaStream_t s) {
    if (!x || !f.freqs || na < 1 || na > 768 || f.vpp != 64 || f.pos < 0 || f.pos > INT32_MAX - (na - 1) ||
        (f.rd != 32 && f.rd != 64 && f.rd != 128) || f.pos_step != 1 || f.w || f.inverse || f.quant ||
        f.dst || f.pdst || f.use_pos_row || f.use_pdst_row || !qslice17_enabled(id)) return false;
    strata_ds4_launch(qslice17_kernel, na * 64 * f.rd / 256, 256, 0, s, x, f.freqs, f.pos, f.rd);
    return true;
}
