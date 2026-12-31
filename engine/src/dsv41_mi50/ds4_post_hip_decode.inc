// Each thread shares one five-expert reduction across a group of the
// four residual streams. A null plan entry can point to an unwritten
// partial row. Keep its explicit zero in the ordered FMA chain.
template<int NT, int Outputs>
__global__ void __launch_bounds__(NT) mx_post_kernel(const CombArgs a, const HCPost dest) {
    constexpr int D = 5120, H = 4;
    static_assert(D % NT == 0 && H % Outputs == 0);
    const int t = blockIdx.y, e = (blockIdx.x % (D / NT)) * NT + threadIdx.x;
    const int first = blockIdx.x / (D / NT) * Outputs;
    // Load the five pointers together. Start reading the mapped host
    // response before gathering the independent local partials.
    unsigned long long plan[5];
    __builtin_memcpy(plan, a.plan_ptr + t * 8, sizeof(plan));
    const bool has_cpu = a.cpu_flag != nullptr && a.cpu_flag[t];
    const float cpu = has_cpu ? a.cpu_part[(size_t) t * a.cpu_stride + e] : 0.0f;
    float p[5];
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        const int row = t * 8 + i;
        p[i] = plan[i] != 0ull ? a.part[row * D + e] : 0.0f;
    }
    // Inlining combine here avoids taking a private address for cpu.
    float y = 0.0f;
#pragma unroll
    for (int i = 0; i < 5; ++i) y = __fmaf_rn(a.plan_w[t * 8 + i], p[i], y);
    if (has_cpu) y = __fadd_rn(y, cpu);
    y = __fadd_rn(y, a.sh_out != nullptr ? a.sh_out[t * D + e] : 0.0f);
    const float* r = dest.residual + t * H * D + e;
    float z[Outputs];
    // hc_post rounds post*y first. In the unrolled loop HIP otherwise
    // contracts this product into the first residual term instead.
#pragma unroll
    for (int i = 0; i < Outputs; ++i) z[i] = __fmul_rn(dest.post[t * 8 + first + i], y);
#pragma unroll
    for (int j = 0; j < H; ++j) {
        const float h = r[j * D];
#pragma unroll
        for (int i = 0; i < Outputs; ++i)
            z[i] = __fmaf_rn(dest.comb[t * 64 + j * H + first + i], h, z[i]);
    }
#pragma unroll
    for (int i = 0; i < Outputs; ++i) dest.out[(t * H + first + i) * D + e] = z[i];
}
