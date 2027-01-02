// Busy experts, fixed 1214 shapes. Gate, up and the first input gather are
// independent. Output layout and the two BLAS calls stay exactly as before.
#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
namespace moe17m {
constexpr int dim = 5120, ff = 2304, groups = dim * ff / 8;
constexpr int steps = 4, blocks = groups / (kThreads * steps);
static_assert(kThreads == 256 && blocks * kThreads * steps == groups);

template<int T>
__global__ void __launch_bounds__(kThreads) prepare(const uint8_t* gate, const uint8_t* up,
                                                     uint4* __restrict__ weights, const uint4* x,
                                                     const int* idx, int rows, uint4* __restrict__ gathered) {
    static_assert(T == kIQ2_XXS || T == kIQ2_XS || T == kIQ2_S);
    const int block = (int) blockIdx.x;
    // Block-uniform branch. Padding threads on the last gather block do
    // not participate in the lookup table barrier or touch any memory.
    if (block >= 2 * blocks) {
        const int i = (block - 2 * blocks) * kThreads + threadIdx.x;
        if (i < rows * (dim / 8)) {
            const int r = i / (dim / 8);
            gathered[i] = x[(size_t) idx[r] * (dim / 8) + i % (dim / 8)];
        }
        return;
    }
    __shared__ __align__(16) uint32_t tab[Ty<T>::TAB];
    load_tab<T>(tab);
    __syncthreads();
    const int side = block >= blocks;
    const auto* src = side ? up : gate;
    // 5120 is divisible by 256. The flat codebook index never crosses
    // a block boundary differently from deq8 on a row-relative address.
#pragma unroll 2
    for (int step = 0; step < steps; ++step) {
        const int i = ((block - side * blocks) * steps + step) * kThreads + threadIdx.x;
        float w[8];
        deq8<T>(src, i >> 2, i & 3, tab, w);
        union { uint4 vec; uint16_t halfs[8]; } result;
#pragma unroll
        for (int j = 0; j < 8; ++j) result.halfs[j] = __half_as_ushort(__float2half_rn(w[j]));
        weights[side * groups + i] = result.vec;
    }
}

static bool enabled(int type, int k, int n, int rows) {
    static const int mode = [] {
        const char* v = std::getenv("DS4_MI50_MOE17M");
        return v && !std::strcmp(v, "1") ? 1 : v && !std::strcmp(v, "2") ? 2 : 0;
    }();
    if (!mode || k != dim || n != ff || rows < 24 || rows > 1024 ||
        (type != kIQ2_XXS && (mode != 2 || (type != kIQ2_XS && type != kIQ2_S)))) return false;
    int id = -1;
    if (cudaGetDevice(&id) != cudaSuccess || id < 0) return false;
    static thread_local int verified = -1;
    if (verified != id) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, id) != cudaSuccess || p.warpSize != 64 ||
            std::strncmp(p.gcnArchName, "gfx906", 6) ||
            (p.gcnArchName[6] && p.gcnArchName[6] != ':')) return false;
        verified = id;
    }
    return true;
}
}  // namespace moe17m
#endif

bool f16_rows(int type, const uint8_t* gate, const uint8_t* up, int k, int n, uint16_t* dst,
              const uint16_t* x, const int* idx, int rows, uint16_t* gathered, bool& ready, cudaStream_t s) {
    ready = false;
#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
    if (moe17m::enabled(type, k, n, rows) && gate && up && dst && x && idx && gathered &&
        !((uintptr_t(gate) | uintptr_t(up)) & 1u) &&
        !((uintptr_t(dst) | uintptr_t(x) | uintptr_t(gathered)) & 15u)) {
        // fat_w and fat_x are separate device allocations. Both are dead
        // until the first GEMM on s. Later pieces use the original gather.
        const int grid = 2 * moe17m::blocks + (rows * (k / 8) + kThreads - 1) / kThreads;
#define MOE17M_RUN(T) strata_ds4_launch(moe17m::prepare<T>, grid, kThreads, 0, s, gate, up, \
            reinterpret_cast<uint4*>(dst), reinterpret_cast<const uint4*>(x), idx, rows, reinterpret_cast<uint4*>(gathered))
        if (type == kIQ2_XXS) MOE17M_RUN(kIQ2_XXS);
        else if (type == kIQ2_XS) MOE17M_RUN(kIQ2_XS);
        else MOE17M_RUN(kIQ2_S);
#undef MOE17M_RUN
        if (cudaGetLastError() != cudaSuccess) return false;
        ready = true;
        return true;
    }
#else
    (void) x; (void) idx; (void) rows; (void) gathered;
#endif
    return f16_rows(type, gate, k, n, dst, k, s) &&
           f16_rows(type, up, k, n, dst + (size_t) n * k, k, s);
}
