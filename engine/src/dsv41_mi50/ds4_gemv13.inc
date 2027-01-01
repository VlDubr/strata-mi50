// Stage the activation once for all output rows in a block. Each physical
// lane handles one, two or four of the original 32 reduction lanes. Keep
// their FMA chains independent until the original XOR reduction begins.
namespace mi50_gemv13 {
template<int NC, int K, int NT, int Lanes, int Mode, int Unroll>
__global__ void __launch_bounds__(NT) q5(const Jobs jobs) {
    static_assert((NC == 1 || NC == 2) && (K == 4096 || K == 5120 || K == 8192));
    static_assert((Lanes == 8 || Lanes == 16 || Lanes == 32) && NT % 64 == 0);
    constexpr int count = K / 32, entries = NC * count, parts = 32 / Lanes;
    const MvJob& b = jobs.j[blockIdx.y];
    const int tid = threadIdx.x, row = blockIdx.x * (NT / Lanes) + tid / Lanes;
    const int lane = tid & (Lanes - 1);
    __shared__ int4 xa[entries], xb[entries];
    __shared__ float xd[entries];
    __shared__ int16_t xs[entries][2];
    for (int i = tid; i < entries; i += NT) {
        const int4* x = (const int4*) (b.xq + i * 32);
        xa[i] = x[0];
        xb[i] = x[1];
        xd[i] = b.xd[i];
        xs[i][0] = b.xs[2 * i];
        xs[i][1] = b.xs[2 * i + 1];
    }
    __syncthreads();
    if (row >= b.n) return;
    const uint8_t* w = b.w + (size_t) row * b.ld;
    float acc[NC][parts] = {};
#pragma unroll Unroll
    for (int kb = lane; kb < count; kb += Lanes) {
        Sub sub;
        mi50_gemv::unpack<Mode>(w + (kb / 8) * Ty<kQ5_K>::B, lane & 7, sub);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int pos = c * count + kb;
            const float dot = mi50_gemv::q5_dot(sub, xa[pos], xb[pos], xs[pos]);
            const float next = fmaf(xd[pos], dot, acc[c][0]);
            // Each complete turn of the register queue advances 1024
            // weights, so all three K values end with the original order.
#pragma unroll
            for (int i = 0; i < parts - 1; ++i) acc[c][i] = acc[c][i + 1];
            acc[c][parts - 1] = next;
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int split = parts / 2; split; split /= 2) {
#pragma unroll
            for (int i = 0; i < split; ++i)
                acc[c][i] = __fadd_rn(acc[c][i], acc[c][i + split]);
        }
        float v = acc[c][0];
        if constexpr (Lanes == 32) v = mi50_iq::reduce_gate(v);
        else {
#if defined(__gfx906__)
            // Only lane zero of each group publishes the final value.
            if constexpr (Lanes == 16)
                v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 15, 15, false));
            v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x12c, 15, 15, false));
            v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 15, 15, false));
            v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 15, 15, false));
#else
#pragma unroll
            for (int offset = Lanes / 2; offset; offset >>= 1)
                v += __shfl_xor_sync(0xffffffffu, v, offset);
#endif
        }
        if (!lane) b.y[c * b.ycs + row] = b.alpha * v + (b.bias ? b.bias[row] : 0.0f);
    }
}

template<int NC, int K, int NT, int Lanes, int Mode, int Unroll>
inline void launch(const Jobs& jobs, int nj, int n, cudaStream_t s) {
    constexpr int rows = NT / Lanes;
    const dim3 grid((n + rows - 1) / rows, nj);
    strata_ds4_launch(q5<NC, K, NT, Lanes, Mode, Unroll>, grid, NT, 0, s, jobs);
}

// wo_b at NC=1 stages the activation in two 4096-element tiles. Reusing
// 5 KiB of LDS instead of 10 KiB allows more resident thread blocks.
__global__ void __launch_bounds__(256) wo_b(const Jobs jobs) {
    constexpr int tile = 128, nt = 256;
    const MvJob& b = jobs.j[blockIdx.y];
    const int tid = threadIdx.x, row = blockIdx.x * (nt / 32) + tid / 32;
    const int lane = tid & 31;
    __shared__ int4 xa[tile], xb[tile];
    __shared__ float xd[tile];
    __shared__ int16_t xs[tile][2];
    float sum = 0.0f;
    const uint8_t* w = b.w + (size_t) (row < b.n ? row : 0) * b.ld;
#pragma unroll 1
    for (int base = 0; base < 8192 / 32; base += tile) {
        // Every wave must finish reading the preceding tile before reuse.
        if (base) __syncthreads();
        if (tid < tile) {
            const int src = base + tid;
            const int4* x = (const int4*) (b.xq + src * 32);
            xa[tid] = x[0];
            xb[tid] = x[1];
            xd[tid] = b.xd[src];
            xs[tid][0] = b.xs[2 * src];
            xs[tid][1] = b.xs[2 * src + 1];
        }
        __syncthreads();
        if (row >= b.n) continue;
#pragma unroll 1
        for (int j = lane; j < tile; j += 32) {
            Sub sub;
            mi50_gemv::unpack<15>(w + ((base + j) / 8) * Ty<kQ5_K>::B, lane & 7, sub);
            const float dot = mi50_gemv::q5_dot(sub, xa[j], xb[j], xs[j]);
            sum = fmaf(xd[j], dot, sum);
        }
    }
    if (row >= b.n) return;
    const float v = mi50_iq::reduce_gate(sum);
    if (!lane) b.y[row] = b.alpha * v + (b.bias ? b.bias[row] : 0.0f);
}

inline bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("DS4_MI50_GEMV13");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}

// Only called after the gfx906 wave64 and homogeneous job checks in mv_nc.
// The two 5120-wide projections use the same specialization for a given NC.
template<int NC>
inline bool dispatch(const Jobs& jobs, int nj, int n, cudaStream_t s) {
    switch (jobs.j[0].k) {
        case 4096: launch<NC, 4096, 768, 32, NC == 1 ? 31 : 3, 1>(jobs, nj, n, s); break;
        case 5120:
            if constexpr (NC == 1) launch<1, 5120, 256, 32, 15, 1>(jobs, nj, n, s);
            else                   launch<2, 5120, 512, 32, 3, 1>(jobs, nj, n, s);
            break;
        case 8192:
            if constexpr (NC == 1) {
                const dim3 grid((n + 7) / 8, nj);
                strata_ds4_launch(wo_b, grid, 256, 0, s, jobs);
            } else launch<2, 8192, 768, 32, 3, 1>(jobs, nj, n, s);
            break;
        default: return false;
    }
    return true;
}
}  // namespace mi50_gemv13
