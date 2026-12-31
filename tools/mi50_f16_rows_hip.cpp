// Standalone probe. Link the same two object files as the MI50 engine.
// From the repository root, with OBJ pointing to the directory containing ds4_iq.cu.o:
// hipcc -std=c++17 --offload-arch=gfx906 -O3 -Iengine/src/dsv41_mi50 -Iengine/include/strata/hip_compat -c tools/mi50_f16_rows_hip.cpp -o /tmp/f16-check.o
// hipcc --offload-arch=gfx906 /tmp/f16-check.o "$OBJ"/ds4_{iq,tq}.cu.o -o /tmp/f16-check
// DS4_MI50_F16_ROWS=0 /tmp/f16-check
// DS4_MI50_F16_ROWS=1 /tmp/f16-check
#include "ds4_iq.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace iq = strata::ds4::gguf::iq;

static void check(hipError_t err) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(err));
        std::exit(1);
    }
}

int main() {
    const char* mode = std::getenv("DS4_MI50_F16_ROWS");
    if (!mode || (std::strcmp(mode, "0") && std::strcmp(mode, "1"))) return 2;
    hipDeviceProp_t dev{};
    check(hipGetDeviceProperties(&dev, 0));
    if (std::strncmp(dev.gcnArchName, "gfx906", 6) || (dev.gcnArchName[6] && dev.gcnArchName[6] != ':')) return 2;
    std::printf("device %s, DS4_MI50_F16_ROWS=%s\n", dev.gcnArchName, mode);
    hipEvent_t start, stop;
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));
    std::mt19937 rng(1214);
    for (int type : {iq::kIQ2_XXS, iq::kIQ2_XS, iq::kIQ2_S, iq::kQ3_K}) {
        const int k = type == iq::kQ3_K ? 2304 : 5120, n = type == iq::kQ3_K ? 5120 : 2304;
        const int bytes = iq::block_bytes(type);
        std::vector<uint8_t> weights(iq::row_bytes(type, k) * n);
        for (auto& v : weights) v = (uint8_t) rng();
        // Keep the half scale finite and exercise both signs.
        for (size_t i = type == iq::kQ3_K ? 108 : 0; i < weights.size(); i += bytes)
            weights[i + 1] = (uint8_t) ((weights[i + 1] & 0x9f) | 0x10);
        uint8_t* w;
        uint16_t* out;
        const size_t count = (size_t) k * n;
        std::vector<uint16_t> ref(count + 32), got(count + 32);
        const size_t size = ref.size() * sizeof(uint16_t);
        check(hipMalloc(&w, weights.size()));
        check(hipMalloc(&out, size));
        check(hipMemcpy(w, weights.data(), weights.size(), hipMemcpyHostToDevice));
        // Each row is an integer number of blocks. Combining adjacent
        // rows forces the original path and preserves the packed bytes.
        check(hipMemset(out, 0xa5, size));
        if (!iq::f16_rows(type, w, k * 2, n / 2, out, k * 2, nullptr)) return 1;
        check(hipMemcpy(ref.data(), out, size, hipMemcpyDeviceToHost));
        if (!std::all_of(ref.begin() + count, ref.end(), [](uint16_t v) { return v == 0xa5a5; })) return 1;
        check(hipMemset(out, 0x5a, count * sizeof(uint16_t)));
        const auto launch = [&] {
            if (!iq::f16_rows(type, w, k, n, out, k, nullptr)) std::exit(1);
        };
        launch();
        check(hipMemcpy(got.data(), out, size, hipMemcpyDeviceToHost));
        const auto bad = std::mismatch(got.begin(), got.end(), ref.begin());
        if (bad.first != got.end()) {
            std::fprintf(stderr, "type %d mismatch at %zu: %04x vs %04x\n", type,
                         (size_t) (bad.first - got.begin()), *bad.first, *bad.second);
            return 1;
        }
        float us[7];
        for (float& sample : us) {
            check(hipEventRecord(start, nullptr));
            for (int r = 0; r < 100; ++r) launch();
            check(hipEventRecord(stop, nullptr));
            check(hipEventSynchronize(stop));
            float ms = 0;
            check(hipEventElapsedTime(&ms, start, stop));
            sample = ms * 10.f;
        }
        std::sort(us, us + 7);
        std::printf("type %d, k=%d n=%d, %zu exact half values, median %.3f us\n", type, k, n, count, us[3]);
        check(hipFree(out));
        check(hipFree(w));
    }
    check(hipEventDestroy(start));
    check(hipEventDestroy(stop));
}
