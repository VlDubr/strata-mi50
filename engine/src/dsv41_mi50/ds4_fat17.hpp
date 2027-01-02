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
    unsigned long long gate = 0, down = 0, refused = 0, queries = 0;
    unsigned long long engram = 0, engram_refused = 0, wqa = 0, wkv = 0;
    unsigned long long query_tail = 0, eg_tail = 0, wqa_tail = 0, wkv_tail = 0;
    bool dense3 = false, gu_small = false, gu_wide = false;
    bool enabled = false, dense = false, extended = false, dense2 = false, filtered = false;

    void prepare(int device, hipStream_t s, int dim, int ff, const char* mode, const char* query = nullptr) {
        const bool extra = mode && !std::strcmp(mode, "2");
        const bool wide = mode && !std::strcmp(mode, "5");
        const bool small = wide || (mode && !std::strcmp(mode, "4"));
        const bool subset = small || (mode && !std::strcmp(mode, "3"));
        if (!mode || (!extra && !subset && std::strcmp(mode, "1")) || dim != 5120 || ff != 2304 || handle) return;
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
        extended = extra;
        filtered = subset;
        gu_small = small;
        gu_wide = wide;
        dense3 = query && !std::strcmp(query, "3");
        dense2 = dense3 || (query && !std::strcmp(query, "2"));
        dense = dense2 || (query && !std::strcmp(query, "1"));
    }

    static int solution(int m, int n, int k, bool extra = false) {
        // On this build the default reduction changes at 482, even though
        // the next power of two is 512. The 482..511 outputs differ.
        if (m == 5120 && k == 2304 && n >= 24 && n <= 481) return -605559675;
        if (m == 4608 && k == 5120) {
            // FAT17=2 adds only the 49..64 gate/up rows checked by mi50_fat17gu.py.
            if (n >= 24 && n <= (extra ? 64 : 48)) return -605559662;
            if (n == 1024) return -605559681;
        }
        return 0;
    }

    int selected(int m, int n, int k) const {
        // FAT17=4/5 retain profile 3 for down and add exact gate/up pieces only.
        // Leave 65..76 on hipBLAS (packet timings), and the mixed wide bands
        // 513..576 and 641..672 on hipBLAS (isolated sweep). Never pad n.
        if (gu_small && m == 4608 && k == 5120) {
            if (n >= 77 && n <= 95) return -605559662;
            if (gu_wide && ((n >= 482 && n <= 512) || (n >= 577 && n <= 640) || (n >= 673 && n < 1024)))
                return n >= 705 && n <= 768 ? -605559682 : -605559681;
        }
        // FAT17=3 keeps only bands faster on all four GPUs in both orders
        // of the p17g routed GEMM measurements. Reuse the verified IDs.
        if (filtered && !(m == 4608 && n == 1024) &&
            !(m == 5120 && ((n >= 33 && n <= 48) || (n >= 65 && n <= 128) || (n >= 193 && n <= 384))))
            return 0;
        return solution(m, n, k, extended);
    }

private:
    bool product(int id, int m, int n, int k, const uint16_t* w, const uint16_t* x, float* y, int ldy) {
        if (!id || !w || !x || !y || ((uintptr_t(w) | uintptr_t(x) | uintptr_t(y)) & 15u)) return false;
        const float one = 1.f, zero = 0.f;
        const auto status = rocblas_gemm_ex(
            handle, rocblas_operation_transpose, rocblas_operation_none, m, n, k, &one,
            w, rocblas_datatype_f16_r, k, x, rocblas_datatype_f16_r, k, &zero,
            y, rocblas_datatype_f32_r, ldy, y, rocblas_datatype_f32_r, ldy, rocblas_datatype_f32_r,
            rocblas_gemm_algo_solution_index, id, 0);
        if (status != rocblas_status_success) {
            // The caller retries the same product with beta=0 on the same stream.
            ++refused;
            enabled = false;
            return false;
        }
        return true;
    }

public:
    bool run(hipStream_t s, int m, int n, int k, const uint16_t* w, const uint16_t* x, float* y) {
        if (!enabled || stream != s || !product(selected(m,n,k), m,n,k, w,x,y, m)) return false;
        if (m == 4608) ++gate;
        else ++down;
        return true;
    }

    // DENSE17=3 adds only measured chunk lengths and their fourth slabs.
    // Keep every other partial product on the original path.
    static bool measured_tail(int n) {
        switch (n) {
            case 745: case 710: // 131072
            case 743: case 741: // 262040
            case 675: case 673: // 65536
            case 731: case 706: // 81920
                return true;
            default: return false;
        }
    }

    // Five full query tiles share the output. The last 128 columns stay on hipBLAS.
    bool query(hipStream_t s, int full, int offset, int m, int n, int k, int ldx, int ldy, float beta,
               const uint16_t* w, const uint16_t* x, float* y, bool fourth = false) {
        if (!dense || !enabled || stream != s || full != 32768 || ldy != full || m != 6528 ||
            offset < 0 || offset > full - m || offset % m || k != 1280 || ldx != k ||
            beta != 0.f || (n != 768 && !(dense3 && fourth && measured_tail(n)))) return false;
        if (!product(-605559663, m,n,k, w,x,y, ldy)) return false;
        if (n == 768) ++queries;
        else ++query_tail;
        return true;
    }

    // EGEMM17 places x16 and kv consecutively in c.o, including on partial slabs.
    bool fuse_engram(hipStream_t s, int full, int offset, int m, int rows, int k, int group,
                     int ldx, int ldy, float beta, const uint16_t* w, const uint16_t* x,
                     const float* y, const float* slab) const {
        return dense2 && enabled && stream == s && !engram_refused && group == 256 &&
               (rows == 768 || (dense3 && (rows == 256 || rows == 512 || measured_tail(rows)))) &&
               full == 25600 && m == 1280 && k == 6144 && ldx == k && ldy == full && beta == 0.f &&
               offset >= 0 && offset <= full - m && offset % m == 0 && w && x && y &&
               x == reinterpret_cast<const uint16_t*>(slab) &&
               uintptr_t(y) - uintptr_t(x) == 768u * 6144 * sizeof(uint16_t) &&
               !((uintptr_t(w) | uintptr_t(x) | uintptr_t(y)) & 15u);
    }

    // Called only for a tile admitted by fuse_engram. At 673/675 rows,
    // a single product differs starting at row 512. Keep its tail separate.
    template<class Blas>
    bool engram_product(int rows, const uint16_t* w, const uint16_t* x, float* y, Blas& blas) {
        const int first = rows == 673 || rows == 675 ? 512 : rows;
        const bool ok = rows == 256 ? product(-605559679, 1280, rows, 6144, w, x, y, 25600)
                                    : blas(first, x, y) == 0;
        if (!ok || (first < rows && blas(rows-first, x + first*6144, y + first*25600) != 0)) {
            ++engram_refused;
            return false; // Retry every group of this tile with beta=0.
        }
        if (rows == 768) ++engram;
        else ++eg_tail;
        return true;
    }

    bool latent(hipStream_t s, int full, int offset, int m, int rows, int k, int ldx, int ldy,
                float beta, const uint16_t* w, const uint16_t* x, float* y) {
        if (!dense2 || !enabled || stream != s || k != 5120 || ldx != k ||
            (rows != 3072 && !(dense3 && rows > 2304 && measured_tail(rows - 2304))) ||
            offset || full != m || ldy != m || (m != 1280 && m != 512) || beta != 0.f) return false;
        if (!product(m == 1280 ? -605559663 : -605559679, m, rows, k, w, x, y, ldy)) return false;
        if (rows == 3072) {
            if (m == 1280) ++wqa;
            else ++wkv;
        } else {
            if (m == 1280) ++wqa_tail;
            else ++wkv_tail;
        }
        return true;
    }

    void report(int device) const {
        if (handle && dense3)
            std::fprintf(stderr, "ds4 dense_ext17 gpu=%d query_tail=%llu eg_tail=%llu wqa_tail=%llu wkv_tail=%llu\n",
                         device, query_tail, eg_tail, wqa_tail, wkv_tail);
        if (handle && dense2)
            std::fprintf(stderr, "ds4 dense17 gpu=%d engram_tiles=%llu engram_refused=%llu wqa=%llu wkv=%llu\n",
                         device, engram, engram_refused, wqa, wkv);
        if (handle && dense) std::fprintf(stderr, "ds4 dense17 gpu=%d query=%llu\n", device, queries);
        if (handle) std::fprintf(stderr, "ds4 fat_blas17 gpu=%d gate=%llu down=%llu refused=%llu\n",
                                device, gate, down, refused);
    }

    void release() {
        if (handle) (void) rocblas_destroy_handle(handle);
        handle = nullptr;
        enabled = false;
        dense = dense2 = dense3 = false;
        extended = filtered = gu_small = gu_wide = false;
    }
#else
    template<class S> void prepare(int, S, int, int, const char*, const char* = nullptr) {}
    template<class S> bool query(S, int, int, int, int, int, int, int, float,
                                const uint16_t*, const uint16_t*, float*, bool = false) { return false; }
    template<class S> bool run(S, int, int, int, const uint16_t*, const uint16_t*, float*) { return false; }
    void report(int) const {}
    void release() {}
#endif
};

} // namespace strata::ds4
