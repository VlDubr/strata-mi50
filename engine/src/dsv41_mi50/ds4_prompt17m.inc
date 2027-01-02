// Long prompt only. The temporary FP32 attention output dies after this
// projection. Match finish_kernel<false> and rows_f16_kernel in that order.
namespace {
__global__ void __launch_bounds__(256) prompt17m_kernel(const float* __restrict__ input,
                                                        uint16_t* __restrict__ out,
                                                        const float* freq, int pos, int rd) {
    const int base = blockIdx.x * 512 + threadIdx.x;
    float r[2] = {input[base], input[base + 256]};
    const float other = __shfl_xor_sync(0xffffffffu, r[1], 1);
    const int rel = (int) threadIdx.x + rd - 256;
    if (rel >= 0) {
        const float ang = (float) (pos + (int) blockIdx.x / 64) * freq[rel >> 1];
        const float c = cosf(ang);
        const float sn = -sinf(ang);
        if ((rel & 1) == 0) r[1] = r[1] * c - other * sn;
        else r[1] = other * sn + r[1] * c;
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float a = warp_max(fabsf(r[j]));
        const float scale = pow2_ceil(fmaxf(a, 1e-4f) * (1.0f / 448.0f));
        const float value = fp8_rt(fminf(fmaxf(r[j] / scale, -448.0f), 448.0f)) * scale;
        out[base + 256 * j] = __half_as_ushort(__float2half_rn(value));
    }
}
}  // namespace

bool prompt17m(int id, const float* x, uint16_t* out, int na, const Finish& f, cudaStream_t s) {
    static const bool enabled = [] {
        const char* v = std::getenv("DS4_MI50_PROMPT17M");
        return v && !std::strcmp(v, "1");
    }();
    if (!enabled || id < 0 || !x || !out || !f.freqs || f.w || f.dst || f.pdst || f.use_pos_row ||
        f.use_pdst_row || f.inverse != 1 || f.quant != 1 || f.vpp != 64 || f.pos_step != 1 ||
        (f.rd != 32 && f.rd != 64 && f.rd != 128) || f.pos < 0 || na < 1 || na > 768 ||
        f.pos > INT32_MAX - (na - 1)) return false;
    const auto a = uintptr_t(x), b = uintptr_t(out), c = uintptr_t(f.freqs);
    const size_t n = (size_t) na * 32768;
    if ((a | b | c) & 3u || (a <= b ? b - a < n * 4 : a - b < n * 2) ||
        (c <= b ? b - c < (size_t) f.rd * 2 : c - b < n * 2)) return false;
    static thread_local int verified = -1;
    if (verified != id) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, id) != cudaSuccess || prop.warpSize != 64 ||
            std::strncmp(prop.gcnArchName, "gfx906", 6) ||
            (prop.gcnArchName[6] && prop.gcnArchName[6] != ':')) return false;
        verified = id;
    }
    strata_ds4_launch(prompt17m_kernel, na * 64, 256, 0, s, x, out, f.freqs, f.pos, f.rd);
    return true;
}
