// One CTA per half head. 32 lanes own a single FP8 and Q8 scale.
// Preserve the finished float vector and write directly into the usual
// eight GGUF activation slots. Token rows are contiguous within each slot.
namespace woa17_detail {
constexpr int Slot = 16 * 32768;
struct Out {
    int8_t* q;
    float* d;
    int16_t* sums;
};

template<bool Fast>
__device__ __forceinline__ float maximum(float v) {
    v=fmaxf(v,hc_xor<16,Fast>(v)); v=fmaxf(v,hc_xor<8,Fast>(v));
    v=fmaxf(v,hc_xor<4,Fast>(v)); v=fmaxf(v,hc_xor<2,Fast>(v));
    return fmaxf(v,hc_xor<1,Fast>(v));
}
template<int Offset,bool Fast>
__device__ __forceinline__ int exchange(int value) {
#if defined(__gfx906__)
    if constexpr(Fast) {
        if constexpr(Offset<=2)
            return __builtin_amdgcn_mov_dpp(value,Offset==1?0xb1:0x4e,15,15,false);
        else
            return __builtin_amdgcn_ds_swizzle(value,31|(Offset<<10));
    }
#endif
    return __shfl_xor_sync(0xffffffffu,value,Offset);
}

template<bool Fast>
__device__ __forceinline__ void pack(Out a, int i, float v) {
    const int lane=i&31;
    const float am=maximum<Fast>(fabsf(v));
    const float sc=am/127.0f;
    const int8_t q=(int8_t)(am>0.f?__float2int_rn(v/sc):0);
    a.q[i]=q;
    if (!lane) a.d[i/32]=sc;
    int hs=q;
    hs+=exchange<8,Fast>(hs); hs+=exchange<4,Fast>(hs);
    hs+=exchange<2,Fast>(hs); hs+=exchange<1,Fast>(hs);
    if (!(lane&15)) a.sums[i/16]=(int16_t)hs;
}

template<bool Pair>
__global__ void __launch_bounds__(256) kernel(float* x, const float* freq, int rd, int p0, int p1, Out a) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int t = Pair ? i / 32768 : 0;
    const int pos = t ? p1 : p0;
    const int j = (i % 512) - (512 - rd);
    float v = x[i];
    if (j >= 0) {
        const float other = __shfl_xor_sync(0xffffffffu, v, 1);
        const float ang = (float) pos * freq[j >> 1];
        const float c = cosf(ang), sn = -sinf(ang);
        if (!(j & 1)) v = v * c - other * sn;
        else v = other * sn + v * c;
    }
    const float peak = maximum<true>(fabsf(v));
    const float s = pow2_ceil(fmaxf(peak, 1.e-4f) * (1.f / 448.f));
    const float y = fp8_rt(fminf(fmaxf(v / s, -448.f), 448.f)) * s;
    x[i] = y;
    pack<true>(a, ((i % 32768) / 4096) * Slot + t * 4096 + i % 4096, y);
}
}  // namespace woa17_detail

bool woa17_enabled(int id, int t) {
    static const int max_t = [] {
        const char* v = std::getenv("DS4_MI50_WOA17");
        if (!v || std::getenv("DS4_QUANT_SINGLE")) return 0;
        return !std::strcmp(v, "2") ? 2 : !std::strcmp(v, "1") ? 1 : 0;
    }();
    if (t < 1 || t > max_t || id < 0) return false;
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

bool woa17(float* x, int t, const Finish& f, int8_t* q, float* d, int16_t* sums, cudaStream_t s) {
    if (!x || !q || !d || !sums || !f.freqs || f.vpp != 64 || f.pos_step != 1 ||
        (f.rd != 32 && f.rd != 64 && f.rd != 128) || f.w || f.inverse != 1 || f.quant != 1 ||
        f.dst || f.pdst || f.use_pdst_row || (t != 1 && t != 2)) return false;
    int p0 = f.pos, p1 = 0;
    if (f.use_pos_row) {
        if (t != 2 || f.use_pos_row != 1 || f.pos_row[0] < 0 || f.pos_row[1] < 0) return false;
        p0 = f.pos_row[0];
        p1 = f.pos_row[1];
    } else {
        if (p0 < 0 || p0 > INT32_MAX - (t - 1)) return false;
        if (t == 2) p1 = p0 + 1;
    }
    woa17_detail::Out a{q, d, sums};
    if (t == 2) strata_ds4_launch(woa17_detail::kernel<true>, 256, 256, 0, s, x, f.freqs, f.rd, p0, p1, a);
    else strata_ds4_launch(woa17_detail::kernel<false>, 128, 256, 0, s, x, f.freqs, f.rd, p0, p1, a);
    return true;
}
