// tools/mi50_fat17.cpp - controlled HIP microprobe of the fat-MoE ROCm GEMMs on MI50 (gfx906).
//
// The production calls (engine/src/dsv41_mi50/ds4_model.cu, fat_gate_up / fat_down):
//   gate / up: cublasGemmEx(OP_T, OP_N, 2*FF, np, D, 1.0, fat_w, F16, D, fat_x, F16, D,
//                           0.0, fat_gu, F32, 2*FF, COMPUTE_32F, DEFAULT_TENSOR_OP)
//              m=4608 (2*FF), n=np, k=5120 (D), A [4608 x 5120] F16 lda=5120,
//              B [np x 5120] F16 ldb=5120, C/D [np x 4608] F32 ldc=4608
//   down:      cublasGemmEx(OP_T, OP_N, D, n, FF, 1.0, fat_w, F16, FF, h16, F16, FF,
//                           0.0, y, F32, D, COMPUTE_32F, DEFAULT_TENSOR_OP)
//              m=5120 (D), n=n, k=2304 (FF), A [5120 x 2304] F16 lda=2304,
//              B [n x 2304] F16 ldb=2304, C/D [n x 5120] F32 ldc=5120
// Both use the exact production wrapper path (hipblasGemmEx on hipBLAS >= 1, or rocblas_gemm_ex
// standard on the old hipBLAS 0.54 shim), FP16 A/B, FP32 C/D, FP32 compute, no math-mode change.
// This tool compares that production default dispatch against rocBLAS's enumerated solution IDs
// for the same arguments. A candidate is accepted only if its active output matches the production
// output bit for bit (raw 32-bit words) and neither output nor input guard bands are touched.
//
// Build (on the MI50 host, with the same ROCm used by the engine):
//   hipcc -O3 -std=c++17 --offload-arch=gfx906 -x hip tools/mi50_fat17.cpp -o /tmp/mi50_fat17 -lhipblas -lrocblas
//
// Usage:
//   /tmp/mi50_fat17 DEVICE [N ...] [--n LIST] [--shape both|gateup|down]
//                      [--solutions all|ID[,ID...]] [--reps N] [--warmups N] [--seed N] [--check-only]
//   /tmp/mi50_fat17 1 --n 24-511 --shape gateup --solutions -605559675 --seed 1 --check-only
//   Default n: 24,32,48,64,96,128,192,256. Positional N values and --n take comma-separated
//   values and inclusive ranges (e.g. 17,24,32-48); --solutions filters enumerated solution IDs
//   (ranges accepted too). Defaults: gateup+down, all enumerated solutions, reps=3, warmups=1.
//   The per-case line is printed before its candidates; a median over `reps` single-launch event
//   timings is reported for the production default and for each exact candidate.
//
// Exit: 0 completed (candidate mismatches/errors are rejected and counted in the summary);
//       2 usage/HIP/rocBLAS API failure; 3 default dispatch/output/guard/non-finite rejection;
//       4 unrecoverable HIP error in a candidate;
//       5 --check-only completed with missing, rejected or failed candidates.
#define ROCBLAS_BETA_FEATURES_API
#ifndef HIPBLAS_V2
#define HIPBLAS_V2
#endif
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <hipblas/hipblas-version.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

#if defined(hipblasVersionMajor) && (hipblasVersionMajor == 0)
#define MI50_FAT17_OLD_HIPBLAS 1
#else
#define MI50_FAT17_OLD_HIPBLAS 0
#endif

#define HIP_CHECK(call) do { const hipError_t e_ = (call); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "HIP %s:%d: %s: %s\n", __FILE__, __LINE__, #call, hipGetErrorString(e_)); \
    std::exit(2); } } while (0)
#define ROC_CHECK_FATAL(call) do { const rocblas_status s_ = (call); if (s_ != rocblas_status_success) { \
    std::fprintf(stderr, "rocBLAS %s:%d: %s: status=%d\n", __FILE__, __LINE__, #call, (int) s_); \
    std::exit(2); } } while (0)
#if !MI50_FAT17_OLD_HIPBLAS
#define HB_CHECK_FATAL(call) do { const hipblasStatus_t s_ = (call); if (s_ != HIPBLAS_STATUS_SUCCESS) { \
    std::fprintf(stderr, "hipBLAS %s:%d: %s: status=%d\n", __FILE__, __LINE__, #call, (int) s_); \
    std::exit(2); } } while (0)
#endif

namespace {

#if MI50_FAT17_OLD_HIPBLAS
constexpr int kProdSuccess = static_cast<int>(rocblas_status_success);
#else
constexpr int kProdSuccess = static_cast<int>(HIPBLAS_STATUS_SUCCESS);
#endif
constexpr int kRocSuccess = static_cast<int>(rocblas_status_success);

constexpr size_t GUARD_BYTES = 4096;
constexpr size_t GUARD2_BYTES = 2 * GUARD_BYTES;
constexpr size_t GUARD_HALVES = GUARD_BYTES / 2;
constexpr size_t GUARD_WORDS = GUARD_BYTES / 4;
constexpr uint8_t GUARD_BYTE = 0x5a;
constexpr uint32_t GUARD_WORD = 0x5a5a5a5au;

struct ShapeSpec {
    const char* name;
    int m;
    int k;
};

constexpr ShapeSpec kShapes[2] = {{"gateup", 4608, 5120}, {"down", 5120, 2304}};
constexpr int kDefaultN[] = {24, 32, 48, 64, 96, 128, 192, 256};

struct DevBuf {
    void* base = nullptr;
    size_t bytes = 0;
    explicit DevBuf(size_t n) : bytes(n) {
        if (bytes) HIP_CHECK(hipMalloc(&base, bytes));
    }
    ~DevBuf() { if (base) (void) hipFree(base); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

struct Handles {
    rocblas_handle roc = nullptr;
#if !MI50_FAT17_OLD_HIPBLAS
    hipblasHandle_t hip = nullptr;
#endif
    ~Handles() {
        if (roc) (void) rocblas_destroy_handle(roc);
#if !MI50_FAT17_OLD_HIPBLAS
        if (hip) (void) hipblasDestroy(hip);
#endif
    }
};

struct Options {
    int device = -1;
    std::vector<int> shapes{0, 1};
    std::vector<int> nvals{kDefaultN, kDefaultN + sizeof(kDefaultN) / sizeof(kDefaultN[0])};
    std::vector<int> solution_filter;
    bool filter_solutions = false;
    bool n_overridden = false;
    int reps = 3;
    int warmups = 1;
    int seed = 0;
    bool check_only = false;
};

struct Timed {
    bool ok = false;
    double median_ms = 0.0;
    int rb_status = 0;
    hipError_t hip_error = hipSuccess;
};

void usage(const char* p) {
    std::printf("Usage: %s DEVICE [N ...] [options]\n", p);
    std::printf("  DEVICE              HIP device index (MI50 / gfx906 required)\n");
    std::printf("  N ...               positional n (rows) values; comma lists / inclusive ranges (a-b)\n");
    std::printf("  --n LIST            n values (default 24,32,48,64,96,128,192,256)\n");
    std::printf("  --shape NAME        both | gateup | down (aliases: all, gu, dn)\n");
    std::printf("  --solutions LIST    all | signed ID[,ID...] / range a-b (filter enumerated IDs)\n");
    std::printf("  --seed N            nonnegative int for weights and activations (default 0, legacy inputs)\n");
    std::printf("  --check-only        one production reference and one run per selected ID, no timing;\n");
    std::printf("                      exit 5 if no candidates or any missing ID, mismatch, guard or error\n");
    std::printf("  --reps N            timed event launches whose median is reported (default 3)\n");
    std::printf("  --warmups N         extra untimed launches before timing (default 1; checked run separate)\n");
    std::printf("  -h, --help          this text\n");
}

std::string trim_copy(const std::string& s) {
    const size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    const size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

std::string lower_copy(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return s;
}

bool parse_int_strict(const std::string& s, int& out) {
    if (s.empty()) return false;
    char* e = nullptr;
    errno = 0;
    const long v = std::strtol(s.c_str(), &e, 10);
    if (errno == ERANGE || e == s.c_str() || *e != '\0' || v < INT_MIN || v > INT_MAX) return false;
    out = static_cast<int>(v);
    return true;
}

void add_unique(std::vector<int>& v, int x) {
    if (std::find(v.begin(), v.end(), x) == v.end()) v.push_back(x);
}

bool parse_int_list(const std::string& text, std::vector<int>& out, int lo, int hi, std::string& err) {
    size_t p = 0;
    std::unordered_set<int> seen(out.begin(), out.end());
    auto append = [&](int v) { if (seen.insert(v).second) out.push_back(v); };
    while (p <= text.size()) {
        size_t q = text.find_first_of(",;", p);
        if (q == std::string::npos) q = text.size();
        const std::string tok = trim_copy(text.substr(p, q - p));
        if (tok.empty()) {
            err = "empty list element";
            return false;
        } else {
            const size_t dash = tok.find('-', 1);
            if (dash != std::string::npos) {
                int a = 0, b = 0;
                if (!parse_int_strict(trim_copy(tok.substr(0, dash)), a) ||
                    !parse_int_strict(trim_copy(tok.substr(dash + 1)), b) || a > b) {
                    err = "bad range '" + tok + "'";
                    return false;
                }
                if (a < lo || b > hi) {
                    err = "range out of bounds '" + tok + "'";
                    return false;
                }
                if (int64_t(b) - a > 100000) {
                    err = "range too large '" + tok + "'";
                    return false;
                }
                for (int64_t v = a; v <= b; ++v) append(static_cast<int>(v));
            } else {
                int v = 0;
                if (!parse_int_strict(tok, v)) {
                    err = "bad integer '" + tok + "'";
                    return false;
                }
                if (v < lo || v > hi) {
                    err = "value out of bounds '" + tok + "'";
                    return false;
                }
                append(v);
            }
        }
        if (q == text.size()) break;
        p = q + 1;
    }
    return true;
}

Options parse_options(int argc, char** argv) {
    if (argc < 2) {
        usage(argv[0]);
        std::exit(2);
    }
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            usage(argv[0]);
            std::exit(0);
        }
        if (i == 1) {
            int dev = -1;
            if (!parse_int_strict(arg, dev) || dev < 0) {
                std::fprintf(stderr, "invalid device: %s\n", arg.c_str());
                std::exit(2);
            }
            o.device = dev;
            continue;
        }
        std::string opt = arg;
        std::string val;
        bool has_val = false;
        if (arg.rfind("--", 0) == 0) {
            const size_t eq = arg.find('=');
            if (eq != std::string::npos) {
                opt = arg.substr(0, eq);
                val = arg.substr(eq + 1);
                has_val = true;
            }
        }
        auto take = [&]() -> std::string {
            if (has_val) {
                has_val = false;
                return val;
            }
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", opt.c_str());
                std::exit(2);
            }
            return std::string(argv[++i]);
        };
        if (opt == "--n") {
            if (!o.n_overridden) {
                o.nvals.clear();
                o.n_overridden = true;
            }
            std::string err;
            if (!parse_int_list(take(), o.nvals, 1, 65535, err)) {
                std::fprintf(stderr, "invalid --n: %s\n", err.c_str());
                std::exit(2);
            }
        } else if (opt == "--shape" || opt == "--only") {
            const std::string text = take();
            std::vector<int> shapes;
            size_t p = 0;
            while (p <= text.size()) {
                size_t q = text.find(',', p);
                if (q == std::string::npos) q = text.size();
                const std::string s = lower_copy(trim_copy(text.substr(p, q - p)));
                if (!s.empty()) {
                    if (s == "both" || s == "all" || s == "*") {
                        add_unique(shapes, 0);
                        add_unique(shapes, 1);
                    } else if (s == "gateup" || s == "gate_up" || s == "gate-up" || s == "gu" || s == "gate") {
                        add_unique(shapes, 0);
                    } else if (s == "down" || s == "dn") {
                        add_unique(shapes, 1);
                    } else {
                        std::fprintf(stderr, "invalid --shape: %s\n", s.c_str());
                        std::exit(2);
                    }
                }
                if (q == text.size()) break;
                p = q + 1;
            }
            if (shapes.empty()) {
                std::fprintf(stderr, "empty --shape\n");
                std::exit(2);
            }
            o.shapes = shapes;
        } else if (opt == "--solutions" || opt == "--ids") {
            const std::string text = take();
            const std::string low = lower_copy(trim_copy(text));
            if (low == "all" || low == "*") {
                o.filter_solutions = false;
                o.solution_filter.clear();
            } else {
                std::string err;
                if (!parse_int_list(text, o.solution_filter, INT_MIN, INT_MAX, err)) {
                    std::fprintf(stderr, "invalid --solutions: %s\n", err.c_str());
                    std::exit(2);
                }
                o.filter_solutions = true;
            }
        } else if (opt == "--seed") {
            if (!parse_int_strict(trim_copy(take()), o.seed) || o.seed < 0) {
                std::fprintf(stderr, "invalid --seed\n");
                std::exit(2);
            }
        } else if (opt == "--check-only" && !has_val) {
            o.check_only = true;
        } else if (opt == "--reps") {
            int v = 0;
            if (!parse_int_strict(trim_copy(take()), v) || v < 1 || v > 1000) {
                std::fprintf(stderr, "invalid --reps\n");
                std::exit(2);
            }
            o.reps = v;
        } else if (opt == "--warmups") {
            int v = 0;
            if (!parse_int_strict(trim_copy(take()), v) || v < 0 || v > 1000) {
                std::fprintf(stderr, "invalid --warmups\n");
                std::exit(2);
            }
            o.warmups = v;
        } else if (!opt.empty() && opt[0] == '-') {
            std::fprintf(stderr, "unknown option: %s\n", arg.c_str());
            usage(argv[0]);
            std::exit(2);
        } else {
            if (!o.n_overridden) {
                o.nvals.clear();
                o.n_overridden = true;
            }
            std::string err;
            if (!parse_int_list(arg, o.nvals, 1, 65535, err)) {
                std::fprintf(stderr, "invalid n: %s\n", err.c_str());
                std::exit(2);
            }
        }
    }
    if (o.device < 0) {
        std::fprintf(stderr, "missing device\n");
        std::exit(2);
    }
    if (o.check_only) o.reps = o.warmups = 0;
    return o;
}

uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

uint16_t f16_bits(float x) {
    const __half h = __float2half_rn(x);
    uint16_t b = 0;
    std::memcpy(&b, &h, sizeof(b));
    return b;
}

uint16_t varied_f16(uint64_t& state) {
    const uint64_t r = splitmix64(state);
    const double u = static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0);  // [0, 1)
    return f16_bits(static_cast<float>(2.0 * u - 1.0));
}

uint64_t seed_for(bool weights, int shape, int m, int k, int n, int seed) {
    uint64_t s = weights ? 0x243F6A8885A308D3ULL : 0x13198A2E03707344ULL;
    s ^= static_cast<uint64_t>(shape + 1) * 0x9E3779B97F4A7C15ULL;
    s ^= (static_cast<uint64_t>(static_cast<uint32_t>(m)) << 32) ^
         (static_cast<uint64_t>(static_cast<uint32_t>(k)) << 12) ^
         static_cast<uint64_t>(static_cast<uint32_t>(n));
    return s ^ (static_cast<uint64_t>(seed) * 0xD1342543DE82EF95ULL);
}

int production_gemm(const Handles& h, const ShapeSpec& sp, int n, const void* a, const void* b, void* c,
                    int lda, int ldb, int ldc) {
    const float one = 1.0f, zero = 0.0f;
#if MI50_FAT17_OLD_HIPBLAS
    const rocblas_status st = rocblas_gemm_ex(
        h.roc, rocblas_operation_transpose, rocblas_operation_none, sp.m, n, sp.k, &one, a,
        rocblas_datatype_f16_r, lda, b, rocblas_datatype_f16_r, ldb, &zero, c, rocblas_datatype_f32_r, ldc,
        c, rocblas_datatype_f32_r, ldc, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    return static_cast<int>(st);
#else
    const hipblasStatus_t st = hipblasGemmEx(
        h.hip, HIPBLAS_OP_T, HIPBLAS_OP_N, sp.m, n, sp.k, &one, a, HIP_R_16F, lda, b, HIP_R_16F, ldb,
        &zero, c, HIP_R_32F, ldc, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    return static_cast<int>(st);
#endif
}

int roc_default_gemm(rocblas_handle h, const ShapeSpec& sp, int n, const void* a, const void* b, void* c,
                     int lda, int ldb, int ldc) {
    const float one = 1.0f, zero = 0.0f;
    const rocblas_status st = rocblas_gemm_ex(
        h, rocblas_operation_transpose, rocblas_operation_none, sp.m, n, sp.k, &one, a,
        rocblas_datatype_f16_r, lda, b, rocblas_datatype_f16_r, ldb, &zero, c, rocblas_datatype_f32_r, ldc,
        c, rocblas_datatype_f32_r, ldc, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    return static_cast<int>(st);
}

int roc_solution_gemm(rocblas_handle h, const ShapeSpec& sp, int n, const void* a, const void* b, void* c,
                      int lda, int ldb, int ldc, rocblas_int solution) {
    const float one = 1.0f, zero = 0.0f;
    const rocblas_status st = rocblas_gemm_ex(
        h, rocblas_operation_transpose, rocblas_operation_none, sp.m, n, sp.k, &one, a,
        rocblas_datatype_f16_r, lda, b, rocblas_datatype_f16_r, ldb, &zero, c, rocblas_datatype_f32_r, ldc,
        c, rocblas_datatype_f32_r, ldc, rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, solution, 0);
    return static_cast<int>(st);
}

rocblas_status get_solutions(rocblas_handle h, const ShapeSpec& sp, int n, const void* a, const void* b, void* c,
                             int lda, int ldb, int ldc, rocblas_int* list, rocblas_int* count) {
    const float one = 1.0f, zero = 0.0f;
    return rocblas_gemm_ex_get_solutions(
        h, rocblas_operation_transpose, rocblas_operation_none, sp.m, n, sp.k, &one, a,
        rocblas_datatype_f16_r, lda, b, rocblas_datatype_f16_r, ldb, &zero, c, rocblas_datatype_f32_r, ldc,
        c, rocblas_datatype_f32_r, ldc, rocblas_datatype_f32_r,
        rocblas_gemm_algo_solution_index, 0, list, count);
}

template <typename F>
Timed measure_median_ms(hipStream_t stream, hipEvent_t start, hipEvent_t stop, F&& call, int warmups,
                        int reps, int success_status) {
    Timed r;
    for (int i = 0; i < warmups; ++i) {
        const int st = call();
        if (st != success_status) {
            r.rb_status = st;
            return r;
        }
    }
    if (warmups > 0) {
        const hipError_t e = hipStreamSynchronize(stream);
        if (e != hipSuccess) {
            r.hip_error = e;
            return r;
        }
    }
    std::vector<float> times;
    times.reserve(static_cast<size_t>(reps));
    for (int i = 0; i < reps; ++i) {
        hipError_t e = hipEventRecord(start, stream);
        if (e != hipSuccess) {
            r.hip_error = e;
            return r;
        }
        const int st = call();
        if (st != success_status) {
            r.rb_status = st;
            return r;
        }
        e = hipEventRecord(stop, stream);
        if (e != hipSuccess) {
            r.hip_error = e;
            return r;
        }
        e = hipEventSynchronize(stop);
        if (e != hipSuccess) {
            r.hip_error = e;
            return r;
        }
        float ms = 0.0f;
        e = hipEventElapsedTime(&ms, start, stop);
        if (e != hipSuccess) {
            r.hip_error = e;
            return r;
        }
        if (!(ms >= 0.0f) || !std::isfinite(static_cast<double>(ms))) {
            r.hip_error = hipErrorInvalidValue;
            return r;
        }
        times.push_back(ms);
    }
    std::sort(times.begin(), times.end());
    const size_t n = times.size();
    r.median_ms = (n & 1u) ? static_cast<double>(times[n / 2])
                           : 0.5 * (static_cast<double>(times[n / 2 - 1]) + static_cast<double>(times[n / 2]));
    r.ok = true;
    r.rb_status = success_status;
    return r;
}

size_t input_guard_writes(const DevBuf& b, size_t active_bytes, std::vector<uint8_t>& scratch) {
    HIP_CHECK(hipMemcpy(scratch.data(), b.base, GUARD_BYTES, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(scratch.data() + GUARD_BYTES,
                        static_cast<const char*>(b.base) + GUARD_BYTES + active_bytes,
                        GUARD_BYTES, hipMemcpyDeviceToHost));
    size_t changed = 0;
    for (size_t i = 0; i < 2 * GUARD_BYTES; ++i) if (scratch[i] != GUARD_BYTE) ++changed;
    return changed;
}

void reset_input_guards(const DevBuf& b, size_t active_bytes, hipStream_t stream) {
    HIP_CHECK(hipMemsetAsync(b.base, GUARD_BYTE, GUARD_BYTES, stream));
    HIP_CHECK(hipMemsetAsync(static_cast<char*>(b.base) + GUARD_BYTES + active_bytes,
                             GUARD_BYTE, GUARD_BYTES, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
}

size_t output_guard_writes(const std::vector<uint32_t>& full, size_t active_words) {
    size_t changed = 0;
    for (size_t i = 0; i < GUARD_WORDS; ++i) if (full[i] != GUARD_WORD) ++changed;
    const size_t suffix = GUARD_WORDS + active_words;
    for (size_t i = suffix; i < full.size(); ++i) if (full[i] != GUARD_WORD) ++changed;
    return changed;
}

size_t first_diff_word(const uint32_t* a, const uint32_t* b, size_t n) {
    for (size_t i = 0; i < n; ++i) if (a[i] != b[i]) return i;
    return n;
}

bool has_id(const std::vector<int>& v, int id) {
    return std::find(v.begin(), v.end(), id) != v.end();
}

}  // namespace

int main(int argc, char** argv) {
    const Options o = parse_options(argc, argv);
    HIP_CHECK(hipSetDevice(o.device));
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, o.device));
    std::string arch(prop.gcnArchName);
    if (const size_t c = arch.find(':'); c != std::string::npos) arch.resize(c);
    if (arch.rfind("gfx906", 0) != 0) {
        std::fprintf(stderr, "device %d is %s, not a gfx906 MI50\n", o.device, arch.c_str());
        return 2;
    }

    int hip_runtime = 0, hip_driver = 0;
    (void) hipRuntimeGetVersion(&hip_runtime);
    (void) hipDriverGetVersion(&hip_driver);
    char rb_ver[128] = {0};
    if (rocblas_get_version_string(rb_ver, sizeof rb_ver) != rocblas_status_success) {
        std::snprintf(rb_ver, sizeof rb_ver, "unknown");
    }
    char hb_ver[64] = "unknown";
#if defined(hipblasVersionMajor) && defined(hipblasVersionMinor) && defined(hipblasVersionPatch)
    std::snprintf(hb_ver, sizeof hb_ver, "%d.%d.%d", hipblasVersionMajor, hipblasVersionMinor, hipblasVersionPatch);
#endif
    std::string nlist, shlist;
    for (size_t i = 0; i < o.nvals.size(); ++i) {
        if (i) nlist += ",";
        nlist += std::to_string(o.nvals[i]);
    }
    for (size_t i = 0; i < o.shapes.size(); ++i) {
        if (i) shlist += ",";
        shlist += kShapes[o.shapes[i]].name;
    }
    std::printf("meta device=%d arch=%s prod_api=%s hipblas=%s rocblas=%s hip_runtime=%d hip_driver=%d "
                "reps=%d warmups=%d shapes=%s n=%s seed=%d check_only=%d\n",
                o.device, arch.c_str(),
#if MI50_FAT17_OLD_HIPBLAS
                "rocblas",
#else
                "hipblas",
#endif
                hb_ver, rb_ver, hip_runtime, hip_driver, o.reps, o.warmups, shlist.c_str(), nlist.c_str(),
                o.seed, static_cast<int>(o.check_only));
    std::fflush(stdout);

    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    hipEvent_t ev_start = nullptr, ev_stop = nullptr;
    if (!o.check_only) {
        HIP_CHECK(hipEventCreate(&ev_start));
        HIP_CHECK(hipEventCreate(&ev_stop));
    }
    Handles handles;
    ROC_CHECK_FATAL(rocblas_create_handle(&handles.roc));
    ROC_CHECK_FATAL(rocblas_set_stream(handles.roc, stream));
#if !MI50_FAT17_OLD_HIPBLAS
    HB_CHECK_FATAL(hipblasCreate(&handles.hip));
    HB_CHECK_FATAL(hipblasSetStream(handles.hip, stream));
#endif

    std::vector<uint8_t> guard_scratch(2 * GUARD_BYTES);
    size_t total_cases = 0, total_solutions = 0, total_exact = 0, total_mismatch = 0;
    size_t total_guard_reject = 0, total_solution_errors = 0, cases_with_exact = 0;
    int exit_code = 0;
    bool check_failed = false;

    for (const int shape_idx : o.shapes) {
        const ShapeSpec& sp = kShapes[shape_idx];
        const size_t a_elems = static_cast<size_t>(sp.m) * static_cast<size_t>(sp.k);
        const size_t a_bytes = a_elems * sizeof(uint16_t);
        DevBuf da(GUARD2_BYTES + a_bytes);
        void* const a_dev = static_cast<char*>(da.base) + GUARD_BYTES;
        {
            std::vector<uint16_t> ha(2 * GUARD_HALVES + a_elems, static_cast<uint16_t>(0x5a5a));
            uint64_t state = seed_for(true, shape_idx, sp.m, sp.k, 0, o.seed);
            for (size_t i = 0; i < a_elems; ++i) ha[GUARD_HALVES + i] = varied_f16(state);
            HIP_CHECK(hipMemcpy(da.base, ha.data(), ha.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        }

        for (const int n : o.nvals) {
            ++total_cases;
            const size_t b_elems = static_cast<size_t>(n) * static_cast<size_t>(sp.k);
            const size_t b_bytes = b_elems * sizeof(uint16_t);
            const size_t out_elems = static_cast<size_t>(sp.m) * static_cast<size_t>(n);
            const size_t out_bytes = out_elems * sizeof(uint32_t);
            const size_t total_out_bytes = GUARD2_BYTES + out_bytes;
            DevBuf db(GUARD2_BYTES + b_bytes);
            DevBuf dc(total_out_bytes);
            void* const b_dev = static_cast<char*>(db.base) + GUARD_BYTES;
            void* const c_dev = static_cast<char*>(dc.base) + GUARD_BYTES;
            {
                std::vector<uint16_t> hb(2 * GUARD_HALVES + b_elems, static_cast<uint16_t>(0x5a5a));
                uint64_t state = seed_for(false, shape_idx, sp.m, sp.k, n, o.seed);
                for (size_t i = 0; i < b_elems; ++i) hb[GUARD_HALVES + i] = varied_f16(state);
                HIP_CHECK(hipMemcpy(db.base, hb.data(), hb.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
            }
            std::vector<uint32_t> hout(GUARD_WORDS * 2 + out_elems, GUARD_WORD);
            std::vector<uint32_t> ref(out_elems, 0);

            // Production default reference.
            HIP_CHECK(hipMemsetAsync(dc.base, GUARD_BYTE, total_out_bytes, stream));
            // Unwritten words must fail the finite check even if a candidate also skips them.
            HIP_CHECK(hipMemsetAsync(c_dev, 0xff, out_bytes, stream));
            const int pst = production_gemm(handles, sp, n, a_dev, b_dev, c_dev, sp.k, sp.k, sp.m);
            if (pst != kProdSuccess) {
                std::fprintf(stderr, "production gemm failed: status=%d shape=%s n=%d\n", pst, sp.name, n);
                return 2;
            }
            HIP_CHECK(hipStreamSynchronize(stream));
            HIP_CHECK(hipMemcpy(hout.data(), dc.base, total_out_bytes, hipMemcpyDeviceToHost));
            const size_t base_out_guard = output_guard_writes(hout, out_elems);
            if (base_out_guard != 0) {
                std::printf("case shape=%s m=%d k=%d n=%d default_guard_writes=%zu dispatch_match=0 status=reject\n",
                            sp.name, sp.m, sp.k, n, base_out_guard);
                std::fflush(stdout);
                return 3;
            }
            std::memcpy(ref.data(), hout.data() + GUARD_WORDS, out_elems * sizeof(uint32_t));
            size_t nonfinite = 0, first_nonfinite = 0;
            for (size_t i = 0; i < out_elems; ++i) {
                float v = 0.0f;
                std::memcpy(&v, &ref[i], sizeof(v));
                if (!std::isfinite(v)) {
                    if (nonfinite == 0) first_nonfinite = i;
                    ++nonfinite;
                }
            }
            if (nonfinite != 0) {
                std::printf("case shape=%s m=%d k=%d n=%d nonfinite=%zu first=%zu dispatch_match=0 status=reject\n",
                            sp.name, sp.m, sp.k, n, nonfinite, first_nonfinite);
                std::fflush(stdout);
                return 3;
            }
            const size_t base_in_guard = input_guard_writes(da, a_bytes, guard_scratch) +
                                         input_guard_writes(db, b_bytes, guard_scratch);
            if (base_in_guard != 0) {
                std::printf("case shape=%s m=%d k=%d n=%d default_in_guard_writes=%zu dispatch_match=0 status=reject\n",
                            sp.name, sp.m, sp.k, n, base_in_guard);
                std::fflush(stdout);
                return 3;
            }

            char dispatch[96] = "dispatch_match=skipped";
            double default_ms = 0.0;
            if (!o.check_only) {
                // The rocBLAS standard call must be the same dispatch/output as the production wrapper path.
                HIP_CHECK(hipMemsetAsync(dc.base, GUARD_BYTE, total_out_bytes, stream));
                const int rst = roc_default_gemm(handles.roc, sp, n, a_dev, b_dev, c_dev, sp.k, sp.k, sp.m);
                if (rst != kRocSuccess) {
                    std::fprintf(stderr, "rocBLAS default gemm failed: status=%d shape=%s n=%d\n", rst, sp.name, n);
                    std::printf("case shape=%s m=%d k=%d n=%d dispatch_match=0 dispatch_status=%d status=reject\n",
                                sp.name, sp.m, sp.k, n, rst);
                    std::fflush(stdout);
                    return 2;
                }
                HIP_CHECK(hipStreamSynchronize(stream));
                HIP_CHECK(hipMemcpy(hout.data(), dc.base, total_out_bytes, hipMemcpyDeviceToHost));
                const size_t roc_out_guard = output_guard_writes(hout, out_elems);
                const size_t roc_in_guard = input_guard_writes(da, a_bytes, guard_scratch) +
                                            input_guard_writes(db, b_bytes, guard_scratch);
                const bool active_same = std::memcmp(hout.data() + GUARD_WORDS, ref.data(),
                                                     out_elems * sizeof(uint32_t)) == 0;
                if (roc_out_guard != 0 || roc_in_guard != 0 || !active_same) {
                    const size_t first = active_same ? out_elems
                                                     : first_diff_word(hout.data() + GUARD_WORDS, ref.data(), out_elems);
                    std::printf("case shape=%s m=%d k=%d n=%d dispatch_match=0 roc_guard_writes=%zu "
                                "roc_in_guard_writes=%zu first_diff=%zu status=reject\n",
                                sp.name, sp.m, sp.k, n, roc_out_guard, roc_in_guard, first);
                    std::fflush(stdout);
                    return 3;
                }

                // Production default median timing.
                auto prod_call = [&]() {
                    return production_gemm(handles, sp, n, a_dev, b_dev, c_dev, sp.k, sp.k, sp.m);
                };
                const Timed tp = measure_median_ms(stream, ev_start, ev_stop, prod_call, o.warmups, o.reps,
                                                   kProdSuccess);
                if (!tp.ok) {
                    if (tp.hip_error != hipSuccess) {
                        std::fprintf(stderr, "production timing HIP failed: %s\n", hipGetErrorString(tp.hip_error));
                    } else {
                        std::fprintf(stderr, "production timing rocBLAS failed: status=%d\n", tp.rb_status);
                    }
                    return 2;
                }
                default_ms = tp.median_ms;
                std::snprintf(dispatch, sizeof dispatch, "default_ms=%.6f dispatch_match=1", default_ms);
            }

            // Enumerate available solution IDs for this exact shape/layout.
            rocblas_int count = 0;
            const rocblas_status gs0 = get_solutions(handles.roc, sp, n, a_dev, b_dev, c_dev, sp.k, sp.k, sp.m,
                                                     nullptr, &count);
            std::vector<rocblas_int> ids;
            if (gs0 != rocblas_status_success || count < 0) {
                std::printf("case shape=%s m=%d k=%d n=%d %s solutions=0 "
                            "selected=0 get_solutions_status=%d count=%d status=reject\n",
                            sp.name, sp.m, sp.k, n, dispatch, static_cast<int>(gs0), static_cast<int>(count));
                std::fflush(stdout);
                exit_code = 2;
                continue;
            }
            if (count > 0) {
                ids.resize(static_cast<size_t>(count));
                rocblas_int got = count;
                const rocblas_status gs1 = get_solutions(handles.roc, sp, n, a_dev, b_dev, c_dev, sp.k, sp.k,
                                                         sp.m, ids.data(), &got);
                if (gs1 != rocblas_status_success || got < 0 || got > count) {
                    std::printf("case shape=%s m=%d k=%d n=%d %s solutions=0 "
                                "selected=0 get_solutions_status=%d got=%d status=reject\n",
                                sp.name, sp.m, sp.k, n, dispatch, static_cast<int>(gs1), static_cast<int>(got));
                    std::fflush(stdout);
                    exit_code = 2;
                    continue;
                }
                ids.resize(static_cast<size_t>(got));
            }
            std::vector<rocblas_int> selected;
            for (const rocblas_int raw : ids) {
                const int id = static_cast<int>(raw);
                if (o.filter_solutions && !has_id(o.solution_filter, id)) continue;
                if (std::find(selected.begin(), selected.end(), raw) == selected.end()) selected.push_back(raw);
            }
            std::printf("case shape=%s m=%d k=%d n=%d %s solutions=%zu selected=%zu\n",
                        sp.name, sp.m, sp.k, n, dispatch, ids.size(), selected.size());
            std::fflush(stdout);

            // rocBLAS can enumerate negative solution indices on gfx906.
            int best_id = 0;
            bool have_exact = false;
            double best_ms = 0.0;
            const size_t exact_before = total_exact;
            for (const rocblas_int rawid : selected) {
                const int id = static_cast<int>(rawid);
                ++total_solutions;

                // One fresh sentinel run for the bit-exact and guard checks.
                HIP_CHECK(hipMemsetAsync(dc.base, GUARD_BYTE, total_out_bytes, stream));
                const int st = roc_solution_gemm(handles.roc, sp, n, a_dev, b_dev, c_dev, sp.k, sp.k, sp.m,
                                                 rawid);
                if (st != kRocSuccess) {
                    const hipError_t he = hipStreamSynchronize(stream);
                    if (he != hipSuccess) {
                        std::printf("solution shape=%s n=%d id=%d status=error rocblas_status=%d hip_error=%s\n",
                                    sp.name, n, id, st, hipGetErrorString(he));
                        std::fflush(stdout);
                        return 4;
                    }
                    (void) hipGetLastError();
                    std::printf("solution shape=%s n=%d id=%d status=error rocblas_status=%d\n", sp.name, n, id,
                                st);
                    ++total_solution_errors;
                    continue;
                }
                const hipError_t he = hipStreamSynchronize(stream);
                if (he != hipSuccess) {
                    std::printf("solution shape=%s n=%d id=%d status=error hip_error=%s\n", sp.name, n, id,
                                hipGetErrorString(he));
                    std::fflush(stdout);
                    return 4;
                }
                HIP_CHECK(hipMemcpy(hout.data(), dc.base, total_out_bytes, hipMemcpyDeviceToHost));
                const size_t out_guard = output_guard_writes(hout, out_elems);
                const size_t in_guard = input_guard_writes(da, a_bytes, guard_scratch) +
                                        input_guard_writes(db, b_bytes, guard_scratch);
                if (out_guard != 0 || in_guard != 0) {
                    const size_t first = first_diff_word(hout.data() + GUARD_WORDS, ref.data(), out_elems);
                    std::printf("solution shape=%s n=%d id=%d status=guard_reject guard_writes=%zu "
                                "in_guard_writes=%zu first_diff=%zu\n",
                                sp.name, n, id, out_guard, in_guard, first);
                    ++total_guard_reject;
                    if (in_guard != 0) {
                        reset_input_guards(da, a_bytes, stream);
                        reset_input_guards(db, b_bytes, stream);
                    }
                    continue;
                }
                if (std::memcmp(hout.data() + GUARD_WORDS, ref.data(), out_elems * sizeof(uint32_t)) != 0) {
                    const size_t first = first_diff_word(hout.data() + GUARD_WORDS, ref.data(), out_elems);
                    std::printf("solution shape=%s n=%d id=%d status=mismatch first_diff=%zu\n", sp.name, n, id,
                                first);
                    ++total_mismatch;
                    continue;
                }

                // Bit-exact and clean: time the candidate with the same call/arguments.
                if (o.check_only) {
                    std::printf("solution shape=%s n=%d id=%d status=exact\n", sp.name, n, id);
                    ++total_exact;
                    continue;
                }
                auto sol_call = [&]() {
                    return roc_solution_gemm(handles.roc, sp, n, a_dev, b_dev, c_dev, sp.k, sp.k, sp.m, rawid);
                };
                const Timed ts = measure_median_ms(stream, ev_start, ev_stop, sol_call, o.warmups, o.reps,
                                                   kRocSuccess);
                if (!ts.ok) {
                    if (ts.hip_error != hipSuccess) {
                        std::printf("solution shape=%s n=%d id=%d status=error hip_error=%s\n", sp.name, n, id,
                                    hipGetErrorString(ts.hip_error));
                        std::fflush(stdout);
                        return 4;
                    }
                    std::printf("solution shape=%s n=%d id=%d status=error rocblas_status=%d\n", sp.name, n, id,
                                ts.rb_status);
                    ++total_solution_errors;
                    continue;
                }
                const double gain = ts.median_ms > 0.0 ? default_ms / ts.median_ms : 0.0;
                std::printf("solution shape=%s n=%d id=%d status=exact ms=%.6f gain=%.3f\n", sp.name, n, id,
                            ts.median_ms, gain);
                ++total_exact;
                if (!have_exact || ts.median_ms < best_ms) {
                    have_exact = true;
                    best_id = id;
                    best_ms = ts.median_ms;
                }
            }
            if (o.check_only) {
                const size_t exact = total_exact - exact_before;
                const size_t missing = o.filter_solutions ? o.solution_filter.size() - selected.size() : 0;
                const bool ok = missing == 0 && exact > 0 && exact == selected.size();
                if (!ok) check_failed = true;
                if (exact) ++cases_with_exact;
                std::printf("check shape=%s n=%d exact=%zu missing=%zu status=%s\n",
                            sp.name, n, exact, missing, ok ? "pass" : "reject");
            } else if (have_exact) {
                const double gain = best_ms > 0.0 ? default_ms / best_ms : 0.0;
                std::printf("best shape=%s n=%d solution=%d ms=%.6f default_ms=%.6f gain=%.3f\n", sp.name, n,
                            best_id, best_ms, default_ms, gain);
                ++cases_with_exact;
            } else {
                std::printf("best shape=%s n=%d solution=none default_ms=%.6f\n", sp.name, n, default_ms);
            }
            std::fflush(stdout);
        }
    }

    std::printf("summary cases=%zu solutions=%zu exact=%zu mismatch=%zu guard_rejected=%zu errors=%zu "
                "cases_with_exact=%zu\n",
                total_cases, total_solutions, total_exact, total_mismatch, total_guard_reject,
                total_solution_errors, cases_with_exact);
    std::fflush(stdout);
    if (!o.check_only) {
        HIP_CHECK(hipEventDestroy(ev_start));
        HIP_CHECK(hipEventDestroy(ev_stop));
    }
    HIP_CHECK(hipStreamDestroy(stream));
    return exit_code == 0 && check_failed ? 5 : exit_code;
}
