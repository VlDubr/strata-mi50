// gfx906 only. The indices describe specific FP16-in, FP32-out products on
// one rocBLAS build. Other device/library pairs retain the hipBLAS dispatch.
// Reprobe both sides of each boundary with tools/mi50_fat17.cpp before edits.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>

#if defined(STRATA_ROCBLAS_AVAILABLE) && defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
#include <rocblas/rocblas.h>
#endif

namespace strata::ds4 {

struct Fat17Gemm {
#if defined(STRATA_ROCBLAS_AVAILABLE) && defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
    // Each prompt worker owns a Chunk and uses a single ordered stream.
    // Avoid casting a hipBLAS handle to a rocBLAS implementation detail.
    rocblas_handle handle = nullptr;
    hipStream_t stream = nullptr;
    unsigned long long gate = 0, down = 0, refused = 0;
    bool enabled = false;

    void prepare(int device, hipStream_t s, int dim, int ff, const char* mode) {
        if (!mode || std::strcmp(mode, "1") || dim != 5120 || ff != 2304 || handle) return;
        hipDeviceProp_t prop{};
        char version[128]{};
        if (hipGetDeviceProperties(&prop, device) != hipSuccess ||
            std::strncmp(prop.gcnArchName, "gfx906", 6) ||
            (prop.gcnArchName[6] && prop.gcnArchName[6] != ':') ||
            rocblas_get_version_string(version, sizeof version) != rocblas_status_success ||
            std::strcmp(version, "5.6.0.8d1ae90eff7")) return;
        rocblas_handle h = nullptr;
        if (rocblas_create_handle(&h) != rocblas_status_success || !h) return;
        if (rocblas_set_stream(h, s) != rocblas_status_success) {
            (void) rocblas_destroy_handle(h);
            return;
        }
        stream = s;
        handle = h;
        enabled = true;
    }

    static int solution(int m, int n, int k) {
        // On this build the default reduction changes at 482, even though
        // the next power of two is 512. The 482..511 outputs differ.
        if (m == 5120 && k == 2304 && n >= 24 && n <= 481) return -605559675;
        if (m == 4608 && k == 5120) {
            if (n >= 24 && n <= 48) return -605559662;
            if (n == 1024) return -605559681;
        }
        return 0;
    }

    bool run(hipStream_t s, int m, int n, int k, const uint16_t* w, const uint16_t* x, float* y) {
        if (!enabled || stream != s) return false;
        const int id = solution(m, n, k);
        if (!id || ((uintptr_t(w) | uintptr_t(x) | uintptr_t(y)) & 15u)) return false;
        const float one = 1.f, zero = 0.f;
        const auto status = rocblas_gemm_ex(
            handle, rocblas_operation_transpose, rocblas_operation_none, m, n, k, &one,
            w, rocblas_datatype_f16_r, k, x, rocblas_datatype_f16_r, k, &zero,
            y, rocblas_datatype_f32_r, m, y, rocblas_datatype_f32_r, m, rocblas_datatype_f32_r,
            rocblas_gemm_algo_solution_index, id, 0);
        if (status != rocblas_status_success) {
            // The caller retries the same product with beta=0 on the same stream.
            ++refused;
            enabled = false;
            return false;
        }
        if (m == 4608) ++gate;
        else ++down;
        return true;
    }

    void report(int device) const {
        if (handle) std::fprintf(stderr, "ds4 fat_blas17 gpu=%d gate=%llu down=%llu refused=%llu\n",
                                device, gate, down, refused);
    }

    void release() {
        if (handle) (void) rocblas_destroy_handle(handle);
        handle = nullptr;
        enabled = false;
    }
#else
    template<class S> void prepare(int, S, int, int, const char*) {}
    template<class S> bool run(S, int, int, int, const uint16_t*, const uint16_t*, float*) { return false; }
    void report(int) const {}
    void release() {}
#endif
};

} // namespace strata::ds4
