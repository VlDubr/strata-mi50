// The full decode window has two 64-row BF16 tiles and eight selected tiles.
// Split the dots, normalization and value pass without regrouping either sum.
namespace mi50_attw17 {
constexpr int H = 64, D = 512, Pitch = 656;

static bool ready(const AttnRows& ar, int T, const AttnScratch* scr) {
    // At most two sets of 64 rows of 656 floats fit in one unused query.
    static_assert(2 * H * Pitch * sizeof(float) <= 512 * D * sizeof(uint16_t));
    if (T < 1 || T > 2 || ar.gen || !scr || !scr->rows || scr->cap != 512 || scr->max_t <= T ||
        uintptr_t(scr->rows) % alignof(float)) return false;
    for (int t = 0; t < T; ++t)
        if (ar.nsel[t] != 512 || ar.nwin[t] != 128) return false;
    static const int mode = [] {
        const char* v = std::getenv("DS4_MI50_ATW17");
        return v && !std::strcmp(v, "1") ? 1 : v && !std::strcmp(v, "2") ? 2 : 0;
    }();
    return mode == 1 || (mode == 2 && T == 1);
}

__global__ void __launch_bounds__(128) dots(
        const float* __restrict__ q, const uint16_t* __restrict__ win, int win_stride,
        const uint16_t* __restrict__ kv, AttnRows ar, float scale, float* __restrict__ aux) {
    const int tid = threadIdx.x, t = blockIdx.z, lane = tid & 31;
    const int tile = blockIdx.y * 32, h = H * t + blockIdx.x;
    const auto* base = tile < 128 ? win + ((size_t) t * win_stride + ar.win0[t] + tile) * D
                                  : kv + (t * 512 + tile - 128) * D;
    auto* out = aux + h * Pitch + tile;
    float qs[16];
    __builtin_memcpy(qs, q + h * D + lane * 16, sizeof(qs));
#pragma unroll 1
    for (int r = tid / 32; r < 32; r += 8) {
        uint32_t data[2][8];
#pragma unroll
        for (int i = 0; i < 2; ++i)
            __builtin_memcpy(data[i], base + (r + i * 4) * D + lane * 16, 32);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float x = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                x = __fmaf_rn(qs[2*j], bf16f((uint16_t) data[i][j]), x);
                x = __fmaf_rn(qs[2*j+1], bf16f((uint16_t) (data[i][j] >> 16)), x);
            }
            x = mi50_att13::sum(x);
            if (!lane) out[r + i * 4] = x * scale;
        }
    }
}

// One logical warp per tile. The denominator advances in exactly the order
// used by attention<16, 2> and attention<8, 1>, including sink addition.
__global__ void __launch_bounds__(320) norm(float* aux, const float* __restrict__ sink) {
    const int head = blockIdx.x, t = blockIdx.y, h = t * H + head, tid = threadIdx.x;
    const int lane = tid & 31, tile = tid >> 5;
    float* raw = aux + h * Pitch;
    __shared__ float peak[10], partial[10], storage[11];
    const float a = raw[64 * tile + lane], b = raw[64 * tile + lane + 32];
    const float m = warp_max(fmaxf(a, b));
    if (!lane) peak[tile] = m;
    __syncthreads();
    float before = -1.e30f;
#pragma unroll
    for (int i = 0; i < 9; ++i)
        if (i < tile) before = fmaxf(before, peak[i]);
    const float after = fmaxf(before, peak[tile]);
    const float u = expf(a - after), v = expf(b - after);
    raw[64 * tile + lane] = u;
    raw[64 * tile + lane + 32] = v;
    const float sum = mi50_att13::sum(u + v);
    if (!lane) {
        const float adjust = expf(before - after);
        raw[640 + tile] = storage[tile] = adjust;
        partial[tile] = sum;
        if (tile == 9) storage[10] = expf(sink[head] - after);
    }
    __syncthreads();
    if (!tid) {
        float d = 0.f;
#pragma unroll
        for (int i = 0; i < 10; ++i) d = __fmaf_rn(d, storage[i], partial[i]);
        raw[650] = d + storage[10];
    }
}

// Two independent blocks per head, each responsible for 256 columns.
// Every output column visits the 640 rows in order.
__global__ void __launch_bounds__(128) values(
        const float* __restrict__ aux, const uint16_t* __restrict__ win, int win_stride,
        const uint16_t* __restrict__ kv, AttnRows ar, float* __restrict__ out) {
    const int t = blockIdx.y, h = t * H + blockIdx.x, col = (blockIdx.z * 128 + threadIdx.x) * 2;
    const auto* meta = aux + h * Pitch;
    float y0 = 0.f, y1 = 0.f;
#pragma unroll 1
    for (int tile = 0; tile < 10; ++tile) {
        const int row = tile * 64;
        const auto* base = tile < 2 ? win + ((size_t) t * win_stride + ar.win0[t] + row) * D
                                    : kv + (t * 512 + row - 128) * D;
        y0 *= meta[640 + tile];
        y1 *= meta[640 + tile];
#pragma unroll 1
        for (int k = 0; k < 64; k += 16) {
            uint32_t raw[16];
            float weights[16];
            __builtin_memcpy(weights, meta + row + k, sizeof(weights));
#pragma unroll
            for (int j = 0; j < 16; ++j)
                __builtin_memcpy(raw + j, base + (k + j) * D + col, sizeof(uint32_t));
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                y0 = __fmaf_rn(weights[j], bf16f((uint16_t) raw[j]), y0);
                y1 = __fmaf_rn(weights[j], bf16f((uint16_t) (raw[j] >> 16)), y1);
            }
        }
    }
    out[h * D + col] = y0 / meta[650];
    out[h * D + col + 1] = y1 / meta[650];
}
}  // namespace mi50_attw17
