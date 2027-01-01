// MI50 chunked prompt experiments for the DeepSeek 1214 expert shapes.
// The light kernels must use the same Q8 rows, lane assignment and FP32
// reduction tree as light_kernel_rows. The >16-row path remains FP32.
namespace mi50_iq {
static int prompt_mode() {
    static const int flags = [] {
        const char* v = std::getenv("DS4_MI50_PROMPT");
        return v && v[0] >= '1' && v[0] <= '3' && !v[1] ? v[0] - '0' : 0;
    }();
    return flags;   // 1: IQ2 gate/up, 2: Q3_K down, 3: both
}

static int prompt14_mode() {
    static const int flags = [] {
        const char* v = std::getenv("DS4_MI50_PROMPT14");
        return v && v[0] >= '1' && v[0] <= '3' && !v[1] ? v[0] - '0' : 0;
    }();
    return flags;   // 1: 24-row FP32 tiles, 2: light sets, 3: both
}

__device__ __forceinline__ void prompt_q3(Weight* b, int ib, Sub& s) {
    // Both halves of a 32-value sub-block reside in the same lane for
    // prompt Q8, unlike the MI50 decode kernel. Extract their scales together.
    const int is = 2 * ib;
    const uint32_t l = weight2<uint16_t>(b + 96 + (is & 7)) >> ((is & 8) >> 1);
    const uint32_t h = weight2<uint16_t>(b + 104 + (is & 3)) >> ((is & 12) >> 1);
    const uint16_t dbits = weight2<uint16_t>(b + 108);
    const uint4 l0 = weight2<uint4>(b + 32 + 32 * (ib >> 2));
    const uint4 l1 = weight2<uint4>(b + 48 + 32 * (ib >> 2));
    const uint4 h0 = weight2<uint4>(b), h1 = weight2<uint4>(b + 16);
#if defined(__gfx906__) && __has_builtin(__builtin_amdgcn_sched_barrier)
    __builtin_amdgcn_sched_barrier(0);
#endif
    const auto code = [=](uint32_t lo, uint32_t hi) {
        return (int) (((lo >> (2 * (ib & 3))) & 0x03030303u) | (((~hi >> ib) & 0x01010101u) * 0xFCu));
    };
    s.q[0] = code(l0.x, h0.x); s.q[1] = code(l0.y, h0.y);
    s.q[2] = code(l0.z, h0.z); s.q[3] = code(l0.w, h0.w);
    s.q[4] = code(l1.x, h1.x); s.q[5] = code(l1.y, h1.y);
    s.q[6] = code(l1.z, h1.z); s.q[7] = code(l1.w, h1.w);
    const uint32_t scales = (l & 0x0f0fu) | ((h & 0x0303u) << 4);
    s.s0 = (int) (scales & 63) - 32;
    s.s1 = (int) (scales >> 8) - 32;
    s.d = __half2float(__ushort_as_half(dbits));
}

enum class PromptQ8 { Direct, Interleaved, Planar };

template <int T, bool GU, int NE, int NT = kThreads, bool Select = false, PromptQ8 Layout = PromptQ8::Direct>
__global__ void __launch_bounds__(NT) prompt_light(const SetArgs a, const int8_t* __restrict__ xq,
                                                  const float* __restrict__ xd) {
    static_assert(NT >= 128 && NT % 64 == 0 && NE % 2 == 0);
    static_assert((GU ? kFf : kDim) % (NT / 32) == 0);
    constexpr int K = GU ? kDim : kFf, nsb = K / 32;
    constexpr bool Stage = Layout != PromptQ8::Direct, Planar = Layout == PromptQ8::Planar;
    constexpr int step = Planar ? 1 : 2, upper = Planar ? NE * nsb : 1;
    const int e = blockIdx.y, start = a.bounds[e], count = a.bounds[e + 1] - start;
    if (count <= 0 || count > kLightRows) return;
    __shared__ __align__(16) uint32_t tab[GU ? Ty<T>::TAB : 1];
    __shared__ uint2 signs[GU ? 128 : 1];
    if constexpr (GU) {
        if constexpr (Select) {
            const uint2* src = (const uint2*) (T == kIQ2_XXS ? iq2xxs_grid : iq2xs_grid);
            for (int p = threadIdx.x; p < Ty<T>::TAB / 2; p += NT) ((uint2*) tab)[p] = src[p];
        } else load_tab<T>(tab);
        if (threadIdx.x < 128) {
            const uint32_t bits = ksigns8(threadIdx.x);
            signs[threadIdx.x] = make_uint2(byte_mask(bits), byte_mask(bits >> 4));
        }
        __syncthreads();
    }
    const int row = blockIdx.x * (NT / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, ib = lane & 7;
    const uint8_t* w = a.blobs ? a.blobs[e] : a.wbase + (size_t) e * a.stride;
    Weight* blob = (Weight*) w + (size_t) row * row_bytes_t<T>(K);
    for (int base = 0; base < count; base += NE) {
        const int n = min(NE, count - base), q0 = e * kLightRows + base;
        // Q3_K: the same n input rows feed all 16 logical warps. Share
        // their exact Q8 bytes and scales, and drain before the next pass.
        __shared__ int4 activation[Stage ? NE * nsb * 2 : 1];
        __shared__ float scale[Stage ? NE * nsb : 1];
        if constexpr (Stage) {
            if (base > 0) __syncthreads();
            if constexpr (Planar) {
                // Consecutive lanes read consecutive vectors within each half
                // of a Q8 sub-block. Keep the plane stride fixed on odd tails.
                for (int j = threadIdx.x; j < n * nsb; j += NT) {
                    const int offset = 2 * (q0 * nsb + j);
                    activation[j] = ((const int4*) xq)[offset];
                    activation[upper + j] = ((const int4*) xq)[offset + 1];
                    scale[j] = xd[q0 * nsb + j];
                }
            } else {
                for (int j = threadIdx.x; j < n * nsb * 2; j += NT)
                    activation[j] = ((const int4*) xq)[q0 * nsb * 2 + j];
                for (int j = threadIdx.x; j < n * nsb; j += NT)
                    scale[j] = xd[q0 * nsb + j];
            }
            __syncthreads();
        }
        float ag[NE] = {}, au[NE] = {};
#pragma unroll 1
        for (int kb = lane; kb < nsb; kb += 32) {
            Weight* b = blob + (kb >> 3) * Ty<T>::B;
            Sub sg, su;
            if constexpr (GU) {
                Weight *g = b + a.tr[0], *u = b + a.tr[1];
                const uint2 qg = weight2<uint2>(g + 2 + 8 * ib), qu = weight2<uint2>(u + 2 + 8 * ib);
                const uint16_t dg = weight2<uint16_t>(g), du = weight2<uint16_t>(u);
                const int scg = T == kIQ2_XS ? g[66 + ib] : 0;
                const int scu = T == kIQ2_XS ? u[66 + ib] : 0;
#if defined(__gfx906__) && __has_builtin(__builtin_amdgcn_sched_barrier)
                __builtin_amdgcn_sched_barrier(0);
#endif
                unpack_iq2<T, Select>(qg, dg, scg, (const uint2*) tab, signs, sg);
                unpack_iq2<T, Select>(qu, du, scu, (const uint2*) tab, signs, su);
            } else {
                prompt_q3(b + a.tr[2], ib, sg);
            }
            // Load two input rows at a time. Clamp an odd tail to the last
            // live row, so no unwritten scratch row is ever read.
#pragma unroll
            for (int i = 0; i < NE; i += 2) {
                if (i >= n) break;
                const int p = ((Stage ? 0 : q0) + i) * nsb + kb, q = i + 1 < n ? p + nsb : p;
                const int4* x = Stage ? activation : (const int4*) xq;
                const float* d = Stage ? scale : xd;
                const int4 l0 = x[step * p], h0 = x[step * p + upper], l1 = x[step * q], h1 = x[step * q + upper];
                const float d0 = d[p], d1 = d[q];
#if defined(__gfx906__) && __has_builtin(__builtin_amdgcn_sched_barrier)
                __builtin_amdgcn_sched_barrier(0);
#endif
                ag[i] = fmaf(d0, sub_dot<T>(sg, l0, h0), ag[i]);
                ag[i + 1] = fmaf(d1, sub_dot<T>(sg, l1, h1), ag[i + 1]);
                if constexpr (GU) {
                    au[i] = fmaf(d0, sub_dot<T>(su, l0, h0), au[i]);
                    au[i + 1] = fmaf(d1, sub_dot<T>(su, l1, h1), au[i + 1]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            if (i >= n) break;
            const float g = reduce_gate(ag[i]), u = GU ? reduce_gate(au[i]) : 0.f;
            if (!lane) {
                const size_t dst = (size_t) (start - a.row0 + base + i) * a.ldo + row;
                if constexpr (GU) a.h[dst] = __half_as_ushort(__float2half_rn(swiglu(g, u, a.limit)));
                else a.y[dst] = g;
            }
        }
    }
}

// Busy experts stay on the original FP32 path, with one FMA per K and
// no reordering. Change the thread-to-column mapping inside the tile and
// issue the four adjacent inputs of each row together.
static int tile_mode() {
    static const int flags = [] {
        const char* v = std::getenv("DS4_MI50_TILES");
        return v && v[0] >= '1' && v[0] <= '3' && !v[1] ? v[0] - '0' : 0;
    }();
    return flags;
}

template <int T, bool GU, int RM>
__global__ void __launch_bounds__(kThreads) prompt_tile(const SetArgs a) {
    constexpr int K = GU ? kDim : kFf, NT = 2;
    constexpr int NX = BN / NT, RT = RM / (kThreads / NX);
    static_assert(BN == 64 && (RM == 24 || RM == 32 || RM == 64) && kThreads == 256);
    __shared__ __align__(16) uint32_t tab[GU ? Ty<T>::TAB : 1];
    __shared__ float wg[32][BN + 1], wu[GU ? 32 : 1][BN + 1];
    __shared__ __align__(16) float xs[RM][36];
    const int tid = threadIdx.x, tx = tid % NX, ty = tid / NX;
    const int e = blockIdx.z, lo = a.bounds[e] - a.row0, count = a.bounds[e + 1] - a.bounds[e];
    const int first = blockIdx.x * RM, nr = min(RM, count - first);
    if (nr <= 0 || count <= a.skip_le || (a.skip_ge > 0 && count >= a.skip_ge)) return;
    const int row0 = lo + first, col0 = blockIdx.y * BN;
    const int wc = tid >> 2, sub = tid & 3;
    const uint8_t* blob = a.blobs ? a.blobs[e] : a.wbase + (size_t) e * a.stride;
    const uint8_t* w = blob + (size_t) (col0 + wc) * row_bytes_t<T>(K);
    // Each group of eight lanes copies one 32-element input row. Resolve
    // the gather indices once instead of looking them up at each K step.
    constexpr int copies = (RM + 31) / 32;
    int src[copies];
#pragma unroll
    for (int i = 0; i < copies; ++i) {
        const int r = (tid >> 3) + i * 32;
        const int row = row0 + min(r, nr - 1);
        src[i] = RM == 24 && r >= nr ? -1 : (GU ? a.idx[row] : row);
    }
    if constexpr (GU) {
        load_tab<T>(tab);
        __syncthreads();
    }
    float ag[RT][NT] = {}, au[RT][NT] = {};
#pragma unroll 1
    for (int kb = 0; kb < K / 32; ++kb) {
        const int xcol = 4 * (tid & 7);
#pragma unroll
        for (int i = 0; i < copies; ++i) {
            float4 vals{};
            if (src[i] >= 0) {
                const size_t p = (size_t) src[i] * a.ldx + 32 * kb + xcol;
                if constexpr (GU) {
                    __builtin_memcpy(&vals, a.xf + p, sizeof(vals));
                } else {
                    ushort4 h;
                    __builtin_memcpy(&h, a.xh + p, sizeof(h));
                    vals = make_float4(__half2float(__ushort_as_half(h.x)), __half2float(__ushort_as_half(h.y)),
                                       __half2float(__ushort_as_half(h.z)), __half2float(__ushort_as_half(h.w)));
                }
            }
            const int r = (tid >> 3) + i * 32;
            // In a 24-row tile the last wave still decodes weights, but
            // only the first three waves have an input row in shared memory.
            if (RM != 24 || r < RM) __builtin_memcpy(&xs[r][xcol], &vals, sizeof(vals));
        }
        float g[8], u[8];
        deq8<T>(w + a.tr[GU ? 0 : 2], kb, sub, tab, g);
        if constexpr (GU) deq8<T>(w + a.tr[1], kb, sub, tab, u);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            wg[sub * 8 + j][wc] = g[j];
            if constexpr (GU) wu[sub * 8 + j][wc] = u[j];
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < 32; ++kk) {
            float xv[RT], gv[NT], uv[NT];
#pragma unroll
            for (int i = 0; i < RT; ++i) xv[i] = xs[ty * RT + i][kk];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                // Consecutive lanes address different LDS banks. Each
                // thread owns the same columns across all K iterations.
                gv[j] = wg[kk][tx + j * NX];
                if constexpr (GU) uv[j] = wu[kk][tx + j * NX];
            }
#pragma unroll
            for (int i = 0; i < RT; ++i)
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    ag[i][j] = fmaf(xv[i], gv[j], ag[i][j]);
                    if constexpr (GU) au[i][j] = fmaf(xv[i], uv[j], au[i][j]);
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < RT; ++i) {
        const int r = ty * RT + i;
        if (r >= nr) continue;
        const size_t off = (size_t) (row0 + r) * a.ldo + col0 + tx;
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            if constexpr (GU) a.h[off + j * NX] = __half_as_ushort(__float2half_rn(swiglu(ag[i][j], au[i][j], a.limit)));
            else a.y[off + j * NX] = ag[i][j];
        }
    }
}
}  // namespace mi50_iq
