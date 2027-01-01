// Poll one mapped word for both rows. All 20 or 40 consumer workgroups
// read their flags from VRAM in the next kernel on the same stream.
__global__ void mx_stage13_kernel(const int* state, unsigned tag, int T, int* flags) {
    if (threadIdx.x != 0) return;
    unsigned bits;
    while (((bits = *(const volatile int*) state) & ~3u) != tag) __nanosleep(200);
    __threadfence_system();
    flags[0] = bits & 1u;
    if (T == 2) flags[1] = (bits >> 1) & 1u;
}
