// In Q3_K, four 16-weight halves share the same 16 bytes of low
// codes and the same 16 high-bit bytes. Put those four lanes next
// to one another so that each can fetch a quarter of both vectors.
namespace mi50_iq {
template<int I>
__device__ __forceinline__ uint32_t quad_read(uint32_t x) {
#if defined(__gfx906__)
    return __builtin_amdgcn_mov_dpp(x, 0x55 * I, 15, 15, false);
#else
    return __shfl_sync(0xffffffffu, x, I, 4);
#endif
}

template<int NE, int NT, int Unroll, bool Barrier>
__global__ void __launch_bounds__(NT) quad_down(const Args a) {
    const uint8_t* blob;
    int m0, m1;
    if (!group(a, blockIdx.y, blob, m0, m1)) return;
    const int row = blockIdx.x * (NT / 32) + (threadIdx.x >> 5);
    // Each group of 16 lanes owns one 256-weight block. Bits 3, 1
    // and 0 select the original sub-block. Bit 2 selects its half.
    const int lane = threadIdx.x & 31, half_id = (lane >> 2) & 1;
    const int ib = ((lane >> 1) & 4) + (lane & 3);
    const int sc = 2 * ib + half_id;
    Weight* w = (Weight*) blob + a.tr[2] + (size_t) row * row_bytes_t<kQ3_K>(kFf);
    for (int m = m0; m < m1; m += NE) {
        int e[NE];
        float acc[NE] = {};
#pragma unroll
        for (int i = 0; i < NE; ++i)
            e[i] = m + i < m1 && a.grp_ptr ? a.grp_ent[m + i] : m + i;
#pragma unroll Unroll
        for (int blk = lane >> 4; blk < kFf / 256; blk += 2) {
            Weight* b = w + blk * Ty<kQ3_K>::B;
            const uint32_t lo = weight2<uint32_t>(b + 32 + 4 * (lane & 15));
            const uint32_t hi = weight2<uint32_t>(b + 4 * (lane & 7));
            const uint32_t l = b[96 + (sc & 7)] >> ((sc & 8) >> 1);
            const uint32_t h = b[104 + (sc & 3)] >> ((sc & 12) >> 1);
            const uint16_t dbits = weight2<uint16_t>(b + 108);
            int4 act[NE];
            float dx[NE];
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                if (m + i >= m1) continue;
                const int p = e[i] * (kFf / 32) + blk * 8 + ib;
                act[i] = ((const int4*) a.hq)[2 * p + half_id];
                dx[i] = a.hd[p];
            }
#if defined(__gfx906__) && __has_builtin(__builtin_amdgcn_sched_barrier)
            if constexpr (Barrier) __builtin_amdgcn_sched_barrier(0);
#endif
            const int scale = (int) ((l & 15u) | ((h & 3u) << 4)) - 32;
            const float d = __half2float(__ushort_as_half(dbits));
            const int shift = 2 * (ib & 3);
            const auto code = [=](uint32_t low, uint32_t high) {
                return (int) (((low >> shift) & 0x03030303u) | (((~high >> ib) & 0x01010101u) * 0xFCu));
            };
            const int q0 = code(quad_read<0>(lo), quad_read<0>(hi));
            const int q1 = code(quad_read<1>(lo), quad_read<1>(hi));
            const int q2 = code(quad_read<2>(lo), quad_read<2>(hi));
            const int q3 = code(quad_read<3>(lo), quad_read<3>(hi));
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                if (m + i >= m1) continue;
                const int4 x = act[i];
                const int a0 = __dp4a(q1, x.y, __dp4a(q0, x.x, 0));
                const int a1 = __dp4a(q3, x.w, __dp4a(q2, x.z, 0));
                const int part = scale * (a0 + a1);
                // Only lanes with bit 2 clear contribute to the output.
#if defined(__gfx906__)
                const int dot = part + __builtin_amdgcn_mov_dpp(part, 0x12c, 15, 15, false);
#else
                const int dot = part + __shfl_xor_sync(0xffffffffu, part, 4);
#endif
                acc[i] = fmaf(dx[i], __fmul_rn(d, (float) dot), acc[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            if (m + i >= m1) continue;
            float v = acc[i];
            // XOR 16, 8, 2, 1 is the original XOR 8, 4, 2, 1 reduction
            // under the new layout. Skip bit 2, already summed above.
            v += __shfl_xor_sync(0xffffffffu, v, 16);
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

// Use the very same launch geometry in the engine and the standalone
// parity check. Each logical group of 32 lanes writes exactly one row.
template<int T, int NE>
void launch_decode(const Args& a, int groups, cudaStream_t s) {
    static_assert(NE == 1 || NE == 2);
    static_assert(T == kQ3_K || T == kIQ2_XXS || (T == kIQ2_XS && NE == 2));
    constexpr int nt = T == kQ3_K ? 128 : T == kIQ2_XS ? 512 : 256;
    constexpr int rows = T == kQ3_K ? kDim : kFf;
    static_assert(nt % 64 == 0 && rows % (nt / 32) == 0);
    const dim3 grid(rows / (nt / 32), groups);
    if constexpr (T == kQ3_K)
        strata_ds4_launch(quad_down<NE, nt, 1, false>, grid, nt, 0, s, a);
    else if constexpr (NE == 1)
        strata_ds4_launch(gate<T, NE, nt, 5, true>, grid, nt, 0, s, a);
    else
        strata_ds4_launch(gate<T, NE, nt, 1, false>, grid, nt, 0, s, a);
}
}  // namespace mi50_iq
