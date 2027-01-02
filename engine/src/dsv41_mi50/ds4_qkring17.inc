// MI50 decode only. The Q tail, old KV rows and new rows share one launch.
// No other block can read the ring slot that a block is about to replace.
namespace ring17 {
constexpr int N = 128, D = 512, H = 64, RB = kv_row_bytes(kKvFp8, D);
static_assert(RB == 528 && kThreads == 256);
struct Args {
    float* q;
    const float *kvr, *norm, *freq;
    uint16_t* ext;
    uint8_t *ring[2], *backup;
    int pos[2], T, rd;
    float eps;
};

__device__ __forceinline__ float rotate(float val, int j, int pos, const float* freq) {
    const float other = __shfl_xor_sync(0xffffffffu, val, 1);
    const float ang = (float) pos * freq[j >> 1];
    const float c = cosf(ang), sn = sinf(ang);
    if ((j & 1) == 0) return val * c - other * sn;
    return other * sn + val * c;
}

// Q has neither RMS weights nor quantization. Only its last rd values change.
template <bool Multi>
__device__ __forceinline__ void qtail(const Args& a, int b) {
    const int idx = b * 256 + (int) threadIdx.x;
    const int head = idx / a.rd, j = idx - head * a.rd;
    float* dest = a.q + head * D + D - a.rd + j;
    const int t = head / H;
    *dest = rotate(*dest, j, Multi ? a.pos[t] : a.pos[0] + t, a.freq);
}

// Old row r occupies (p0+r)%N. With consecutive tokens, the writer of
// (p0+t)%N owns old row t. With independent rings each writer owns row 0.
template <bool Multi>
__device__ __forceinline__ void read_old(const Args& a, int b) {
    const int t = Multi ? b % a.T : 0, r = Multi ? b / a.T : b;
    const int p = a.pos[t] - N + r;
    const uint8_t* src = a.ring[t] + (p >= 0 ? p % N : 0) * RB;
    uint16_t* dst = a.ext + (t * (N + 1) + r) * D;
#pragma unroll
    for (int e = threadIdx.x; e < D; e += 256)
        dst[e] = p >= 0 ? f2bf16(e4m3_value(src[e]) * ue8m0_val(src[D + e / 32])) : 0;
}

__device__ __forceinline__ float group_max(float a) {
    a = fmaxf(a, hc_xor<16, true>(a));
    a = fmaxf(a, hc_xor<8, true>(a));
    a = fmaxf(a, hc_xor<4, true>(a));
    a = fmaxf(a, hc_xor<2, true>(a));
    return fmaxf(a, hc_xor<1, true>(a));
}

template <bool Multi>
__device__ __forceinline__ void commit(const Args& a, int t) {
    const int pos = Multi ? a.pos[t] : a.pos[0] + t, tid = threadIdx.x;
    uint8_t* row = a.ring[Multi ? t : 0] + (pos % N) * RB;
    if (a.backup) {
        for (int i = tid; i < RB; i += 256) a.backup[t * RB + i] = row[i];
        __syncthreads();
    }
    float x[2], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        x[j] = a.kvr[t * D + tid + j * 256];
        // Match finish_kernel's dynamic loop: round the first square,
        // then accumulate the second with one fused multiply-add.
        ss = fmaf(x[j], x[j], ss);
    }
    const float inv = rsqrtf(block_sum(ss) / float(D) + a.eps);
    uint16_t* dst = a.ext + (N + (Multi ? t * (N + 1) : t)) * D;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int e = tid + j * 256;
        float v = x[j] * inv * a.norm[e];
        if (e >= D - a.rd) v = rotate(v, e - (D - a.rd), pos, a.freq);
        const float peak = group_max(fabsf(v));
        const float scale = pow2_ceil(fmaxf(peak, 1.e-4f) * (1.f / 448.f));
        const uint16_t bits = f2bf16(fp8_rt(fminf(fmaxf(v / scale, -448.f), 448.f)) * scale);
        dst[e] = bits;
        // ext_to_ring uses the minimal scale for the rounded BF16 values.
        // Reusing the pre-rounding scale can give different ring bytes.
        const float value = bf16f(bits);
        const uint32_t m = __float_as_uint(group_max(fabsf(value)));
        const int k = m == 0 ? 0 : int(m >> 23) - 135 + ((m & 0x7fffffu) > 0x600000u ? 1 : 0);
        row[e] = (uint8_t) e4m3_code(value, k);
        if (!(e & 31)) row[D + e / 32] = (uint8_t) (k + 127);
    }
}

template <bool Multi>
__global__ void __launch_bounds__(256) kernel(Args a) {
    const int b = blockIdx.x, n = Multi ? N * a.T : N;
    if (b >= n) {
        qtail<Multi>(a, b - n);
        return;
    }
    read_old<Multi>(a, b);
    if (b >= a.T) return;
    __syncthreads();   // finish every old-row load before any overwrite
    commit<Multi>(a, b);
}
}  // namespace ring17

bool qkring17(float* q, const float* kvr, const float* norm, const float* freq, uint16_t* ext,
              const RingMulti& rm, bool multi, uint8_t* backup, int T, int rd, float eps, cudaStream_t s) {
    if (!q || !kvr || !norm || !freq || !ext || !rm.ring[0] || (T != 1 && T != 2) ||
        (rd != 32 && rd != 64 && rd != 128) || rm.pos[0] < 0 || rm.pos[0] > INT32_MAX - (T - 1)) return false;
    if (multi && (T != 2 || backup || !rm.ring[1] || rm.ring[0] == rm.ring[1] ||
                  rm.pos[1] < 0 || rm.pos[1] > INT32_MAX)) return false;
    ring17::Args a{q, kvr, norm, freq, ext, {rm.ring[0], multi ? rm.ring[1] : nullptr}, backup,
                   {(int) rm.pos[0], multi ? (int) rm.pos[1] : 0}, T, rd, eps};
    const int n = (multi ? ring17::N * T : ring17::N) + T * ring17::H * rd / 256;
    if (multi) strata_ds4_launch(ring17::kernel<true>, n, 256, 0, s, a);
    else strata_ds4_launch(ring17::kernel<false>, n, 256, 0, s, a);
    return true;
}
