// gfx906 Q3_K down projection for DeepSeek 1214. Sixteen lanes own a
// row and all nine blocks run without a divergent tail. The original
// two 32-lane FMA chains are interleaved, then reduced in the same order.
namespace mi50_iq {
static bool expert13() {
    static const bool enabled = [] {
        const char* v = std::getenv("DS4_MI50_EXPERT13");
        return v && v[0] == '1' && !v[1];
    }();
    return enabled;
}

template<int NE>
__global__ void __launch_bounds__(256) down16(const Args a) {
    constexpr int NT = 256, Unroll = NE == 1 ? 3 : 1;
    static_assert(NE == 1 || NE == 2);
    constexpr int blocks = kFf / 256, subblocks = kFf / 32;
    static_assert(blocks == 9 && NT % 64 == 0 && kDim % (NT / 16) == 0);
    const uint8_t* blob;
    int m0, m1;
    if (!group(a, blockIdx.y, blob, m0, m1)) return;
    const int tid = threadIdx.x, row = blockIdx.x * (NT / 16) + (tid >> 4);
    const int lane = tid & 15, half_id = (lane >> 2) & 1;
    const int ib = ((lane >> 1) & 4) + (lane & 3);
    const int sc = 2 * ib + half_id;
    Weight* w = (Weight*) blob + a.tr[2] + (size_t) row * row_bytes_t<kQ3_K>(kFf);
    __shared__ int4 acts[NE * 2 * subblocks];
    __shared__ float scales[NE * subblocks];

    for (int m = m0; m < m1; m += NE) {
        int e[NE];
        float even[NE] = {}, odd[NE] = {};
#pragma unroll
        for (int i = 0; i < NE; ++i)
            e[i] = m + i < m1 && a.grp_ptr ? a.grp_ent[m + i] : m + i;
        if (m > m0) __syncthreads();
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            if (m + i >= m1) continue;
            for (int p = tid; p < subblocks * 2; p += NT)
                acts[i * subblocks * 2 + p] = ((const int4*) a.hq)[e[i] * subblocks * 2 + p];
            for (int p = tid; p < subblocks; p += NT)
                scales[i * subblocks + p] = a.hd[e[i] * subblocks + p];
        }
        __syncthreads();
#pragma unroll Unroll
        for (int blk = 0; blk < blocks; ++blk) {
            Weight* b = w + blk * Ty<kQ3_K>::B;
            const uint32_t lo = weight2<uint32_t>(b + 32 + 4 * lane);
            const uint32_t hi = weight2<uint32_t>(b + 4 * (lane & 7));
            // The one-entry specialization loads its Q8 values before
            // decoding. With two entries, defer these loads to the dot.
            int4 single{};
            float single_scale = 0;
            if constexpr (NE == 1) {
                single = acts[2 * (blk * 8 + ib) + half_id];
                single_scale = scales[blk * 8 + ib];
            }
            const uint32_t l = b[96 + (sc & 7)] >> ((sc & 8) >> 1);
            const uint32_t h = b[104 + (sc & 3)] >> ((sc & 12) >> 1);
            const uint16_t dbits = weight2<uint16_t>(b + 108);
            const int scale = (int) ((l & 15u) | ((h & 3u) << 4)) - 32;
            const float d = __half2float(__ushort_as_half(dbits));
            const int shift = 2 * (ib & 3);
            const auto code = [=](uint32_t low, uint32_t high) {
                // Select byte 0 (0xfc) or byte 1 (0) of the second
                // operand for each packed weight. No sign extension.
                uint32_t sign;
#if defined(__gfx906__)
                if constexpr (NE == 1)
                    sign = __builtin_amdgcn_perm(0, 0xFC, (high >> ib) & 0x01010101u);
                else
#endif
                    sign = ((~high >> ib) & 0x01010101u) * 0xFCu;
                return (int) (((low >> shift) & 0x03030303u) | sign);
            };
            const int q0 = code(quad_read<0>(lo), quad_read<0>(hi));
            const int q1 = code(quad_read<1>(lo), quad_read<1>(hi));
            const int q2 = code(quad_read<2>(lo), quad_read<2>(hi));
            const int q3 = code(quad_read<3>(lo), quad_read<3>(hi));
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                if (m + i >= m1) continue;
                const int p = i * subblocks + blk * 8 + ib;
                const int4 act = NE == 1 ? single : acts[2 * p + half_id];
                const float dx = NE == 1 ? single_scale : scales[p];
                const int a0 = __dp4a(q1, act.y, __dp4a(q0, act.x, 0));
                const int a1 = __dp4a(q3, act.w, __dp4a(q2, act.z, 0));
                const int part = scale * (a0 + a1);
#if defined(__gfx906__)
                const int dot = part + __builtin_amdgcn_mov_dpp(part, 0x12c, 15, 15, false);
#else
                const int dot = part + __shfl_xor_sync(0xffffffffu, part, 4);
#endif
                const float next = fmaf(dx, __fmul_rn(d, (float) dot), even[i]);
                even[i] = odd[i];
                odd[i] = next;
            }
        }
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            if (m + i >= m1) continue;
            // Nine iterations put original block zero's chain in odd.
            float v = odd[i] + even[i];
#if defined(__gfx906__)
            v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 15, 15, false));
            v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 15, 15, false));
            v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 15, 15, false));
#else
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
#endif
            if (lane == 0) a.part[e[i] * kDim + row] = v;
        }
    }
}

template<int T, int NE>
inline void launch_expert13(const Args& a, int groups, cudaStream_t s) {
    static_assert(NE == 1 || NE == 2);
    static_assert(T == kQ3_K || T == kIQ2_XS || T == kIQ2_XXS);
    if constexpr (T == kQ3_K) {
        strata_ds4_launch(down16<NE>, dim3(kDim / 16, groups), 256, 0, s, a);
    } else {
        constexpr int nt = T == kIQ2_XS && NE == 2 ? 512 : 256;
        constexpr int unroll = T == kIQ2_XXS && NE == 1 ? 5 : 1;
        strata_ds4_launch(gate<T, NE, nt, unroll, NE == 1, true>, dim3(kFf / (nt / 32), groups), nt, 0, s, a);
    }
}
}  // namespace mi50_iq
