// Q5_K decode for 1214 wq_b and w2. Include after ds4_gemv12.inc.
// The caller must check mi50_gemv::eligible and select the exact K and NC.
namespace mi50_sub8 {
template<int NC, int K, int NT, bool Stage, bool Wq17 = false, class Reader = void>
__global__ void __launch_bounds__(NT) q5(const Jobs jobs) {
    static_assert((NC == 1 || NC == 2) && (K == 1280 || K == 2304) && NT % 64 == 0);
    static_assert(!Wq17 || (K == 1280 && Stage && ((NC == 1 && NT == 64) || !std::is_void_v<Reader>)));
    constexpr int count = K / 32, entries = Stage ? NC * count : 1;
    const MvJob& b = jobs.j[blockIdx.y];
    const int tid = threadIdx.x, row = blockIdx.x * (NT / 8) + (tid >> 3), ib = tid & 7;
    __shared__ int4 xa[entries], xb[entries];
    __shared__ float xd[entries];
    __shared__ int16_t xs[entries][2];
    if constexpr (Stage) {
        // A CTA processes 8 or 16 rows sharing the same quantized input.
        for (int i = tid; i < entries; i += NT) {
            const int4* x = (const int4*) (b.xq + i * 32);
            xa[i] = x[0];
            xb[i] = x[1];
            xd[i] = b.xd[i];
            xs[i][0] = b.xs[2 * i];
            xs[i][1] = b.xs[2 * i + 1];
        }
        __syncthreads();
    }
    if (row >= b.n) return;
    const uint8_t* w = b.w + (size_t) row * b.ld;
    // A group of eight lanes simulates four groups from the reference
    // warp. Keep the four independent FMA chains, including the tail.
    float acc[NC][4] = {};
#pragma unroll 1
    for (int block = 0; block < K / 256; ++block) {
        Sub s;
        if constexpr (std::is_void_v<Reader>)
            mi50_gemv::unpack<Wq17 ? 31 : 15>(w + block * Ty<kQ5_K>::B, ib, s);
        else
            Reader::read(b.w, row, block * 8 + ib, s);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int pos = c * count + block * 8 + ib;
            float dot, scale;
            if constexpr (Stage) {
                dot = mi50_gemv::q5_dot(s, xa[pos], xb[pos], xs[pos]);
                scale = xd[pos];
            } else {
                const int4* x = (const int4*) (b.xq + pos * 32);
                dot = mi50_gemv::q5_dot(s, x[0], x[1], b.xs + pos * 2);
                scale = b.xd[pos];
            }
            // Rotate instead of dynamically indexing a register array.
            const float next = fmaf(scale, dot, acc[c][0]);
            acc[c][0] = acc[c][1];
            acc[c][1] = acc[c][2];
            acc[c][2] = acc[c][3];
            acc[c][3] = next;
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        // XOR 16 then 8 within each simulated warp. The remaining XORs
        // never leave the eight physical lanes belonging to this row.
        // Both K values rotate once modulo four (5 or 9 blocks).
        static_assert((K / 256) % 4 == 1);
        const float even = __fadd_rn(acc[c][3], acc[c][1]);
        const float odd = __fadd_rn(acc[c][0], acc[c][2]);
        float v = __fadd_rn(even, odd);
#if defined(__gfx906__)
        if constexpr (Wq17) {
            // Only ib=0 stores. Rotate by four delivers XOR 4 to ib=0..3,
            // then quad permutations finish the same XOR 2,1 tree.
            v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x12c, 15, 15, false));
            v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 15, 15, false));
            v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 15, 15, false));
        } else
#endif
        {
#pragma unroll
            for (int offset = 4; offset; offset >>= 1)
                v += __shfl_xor_sync(0xffffffffu, v, offset);
        }
        if (!ib) b.y[c * b.ycs + row] = b.alpha * v + (b.bias ? b.bias[row] : 0.0f);
    }
}

template<int NC, int K, int NT, bool Stage, bool Wq17 = false>
inline void launch(const Jobs& jobs, int nj, int n, cudaStream_t s) {
    constexpr int rows = NT / 8;
    const dim3 grid((n + rows - 1) / rows, nj);
    strata_ds4_launch(q5<NC, K, NT, Stage, Wq17>, grid, NT, 0, s, jobs);
}

// 1 keeps the original eight-lane kernels. 2 changes only single-token wq_b.
inline int mode() {
    static const int on = [] {
        const char* v = std::getenv("DS4_MI50_SUB8");
        return v && (v[0] == '1' || v[0] == '2') && !v[1] ? v[0] - '0' : 0;
    }();
    return on;
}

inline bool enabled() { return mode() != 0; }

// Called only for eligible GEMV jobs on gfx906 wave64. Each of these
// two K values identifies exactly one tested single-matrix shape.
template<int NC>
inline bool dispatch(const Jobs& jobs, int nj, int n, cudaStream_t s) {
    constexpr int nt = NC == 1 ? 64 : 128;
    switch (jobs.j[0].k) {
        case 1280:
            if constexpr (NC == 1) {
                if (mode() == 2) {
                    launch<1, 1280, nt, true, true>(jobs, nj, n, s);
                    return true;
                }
            }
            launch<NC, 1280, nt, true>(jobs, nj, n, s);
            break;
        case 2304: launch<NC, 2304, nt, true>(jobs, nj, n, s); break;
        default: return false;
    }
    return true;
}
}  // namespace mi50_sub8
