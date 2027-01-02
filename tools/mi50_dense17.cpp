// Standalone gfx906 probe for ds4_model.cu::gemm / layer_chunk.
// Keep mi50_fat17.cpp in this directory. Compile only this translation unit:
// hipcc -O3 -std=c++17 --offload-arch=gfx906 -x hip mi50_dense17.cpp -o dense17 -lhipblas -lrocblas
// ./dense17 --list
// ./dense17 DEVICE FIRST LAST REPS SEED [SIGNED_ID_LIST]
// Case bounds inclusive. REPS=0 checks without timing. An explicit ID list
// makes missing/rejected IDs fail the run (exit 5 after all cases).

// Reuse the production wrapper, signed list parser, RNG, events and handles
// without changing the existing single-file fat probe or linking two mains.
#define main mi50_fat17_unused_main
#include "mi50_fat17.cpp"
#undef main

namespace {

struct Dense {
    ShapeSpec shape;
    int n, ldb, ldc, b0, c0;
};

// Same 128-column rounding as gemm(). Test one full tile and any remainder
// at its actual column offset. wo_a represents the last of eight groups.
constexpr Dense tile(const char* name, int width, int rows, int k, bool tail = false) {
    const int cols = std::max(128, std::min(width, (8 << 20) / k) / 128 * 128);
    const int m = tail ? width % cols : std::min(cols, width);
    return {{name, m, k}, rows, k, width, 0, tail ? width - m : 0};
}

constexpr Dense cases[] = {
    tile("wq_b", 32768, 768, 1280),
    tile("wq_b_tail", 32768, 768, 1280, true),
    {{"wo_a", 1024, 4096}, 768, 32768, 8192, 7*4096, 7*1024},
    tile("wo_b", 5120, 768, 8192),
    tile("shared13", 2304, 3072, 5120),
    tile("shared13_tail", 2304, 3072, 5120, true),
    tile("shared2", 5120, 3072, 2304),
    tile("shared2_tail", 5120, 3072, 2304, true),
    tile("wq_a", 1280, 3072, 5120),
    tile("wkv", 512, 3072, 5120),
};
constexpr int case_count = sizeof cases / sizeof cases[0];

void describe(int index) {
    const auto& d = cases[index];
    std::printf("case index=%d shape=%s m=%d n=%d k=%d lda=%d ldb=%d ldc=%d b0=%d c0=%d\n",
                index, d.shape.name, d.shape.m, d.n, d.shape.k, d.shape.k, d.ldb, d.ldc, d.b0, d.c0);
}

// All offsets are 32-bit words from the allocation base, including guards.
// Transfer only these four indices to the host, even for the 96 MiB wq_b.
struct Diff {
    unsigned a, b, padding, value;
    bool guard() const { return a != UINT_MAX || b != UINT_MAX || padding != UINT_MAX; }
    bool clean() const { return !guard() && value == UINT_MAX; }
};

__global__ void compare_input(const unsigned* data, const unsigned* saved, unsigned words, unsigned* diff) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x) {
        if (data[i] != saved[i]) {
            atomicMin(diff, i);
            return;
        }
    }
}

__global__ void compare_output(const unsigned* data, const unsigned* ref, unsigned words,
                               unsigned ldc, unsigned c0, unsigned m, Diff* diff) {
    unsigned first_bad = UINT_MAX, first_pad = UINT_MAX;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x) {
        const unsigned j = i - static_cast<unsigned>(GUARD_WORDS);
        const bool active = j < words - 2*GUARD_WORDS && (j % ldc - c0) < m;
        const unsigned v = data[i];
        if (!active) {
            if (v != UINT_MAX && first_pad == UINT_MAX) first_pad = i;
        } else if (first_bad == UINT_MAX && (ref ? v != ref[i] : (v & 0x7f800000u) == 0x7f800000u)) {
            first_bad = i;  // A missing reference write is still the NaN sentinel.
        }
    }
    if (first_pad != UINT_MAX) atomicMin(&diff->padding, first_pad);
    if (first_bad != UINT_MAX) atomicMin(&diff->value, first_bad);
}

struct Input {
    DevBuf data, saved;
    const uint16_t* ptr;
    Input(int rows, int stride, int cols, int offset, uint64_t state)
        : data(GUARD2_BYTES + size_t(rows)*stride*sizeof(uint16_t)), saved(data.bytes),
          ptr(static_cast<uint16_t*>(data.base) + GUARD_HALVES + offset) {
        std::vector<uint16_t> host(data.bytes/2, 0x5a5a);
        for (int r = 0; r < rows; ++r)
            for (int j = 0; j < cols; ++j)
                host[GUARD_HALVES + r*stride + offset + j] = varied_f16(state);
        HIP_CHECK(hipMemcpy(saved.base, host.data(), saved.bytes, hipMemcpyHostToDevice));
    }
    void restore(hipStream_t stream) const {
        HIP_CHECK(hipMemcpyAsync(data.base, saved.base, data.bytes, hipMemcpyDeviceToDevice, stream));
    }
    void check(hipStream_t stream, unsigned* diff) const {
        hipLaunchKernelGGL(compare_input, dim3(256), dim3(256), 0, stream,
                           static_cast<const unsigned*>(data.base), static_cast<const unsigned*>(saved.base),
                           unsigned(data.bytes/4), diff);
        HIP_CHECK(hipGetLastError());
    }
};

struct Timing {
    hipStream_t stream = nullptr;
    hipEvent_t start = nullptr, stop = nullptr;
    explicit Timing(int reps) {
        HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        if (reps) {
            HIP_CHECK(hipEventCreate(&start));
            HIP_CHECK(hipEventCreate(&stop));
        }
    }
    ~Timing() {
        if (start) HIP_CHECK(hipEventDestroy(start));
        if (stop) HIP_CHECK(hipEventDestroy(stop));
        HIP_CHECK(hipStreamDestroy(stream));
    }
};

// Keep the stream alive until both BLAS handles have been destroyed.
struct Probe : Timing {
    Handles h;
    DevBuf result{sizeof(Diff)};
    explicit Probe(int reps) : Timing(reps) {
        ROC_CHECK_FATAL(rocblas_create_handle(&h.roc));
        ROC_CHECK_FATAL(rocblas_set_stream(h.roc, stream));
#if !MI50_FAT17_OLD_HIPBLAS
        HB_CHECK_FATAL(hipblasCreate(&h.hip));
        HB_CHECK_FATAL(hipblasSetStream(h.hip, stream));
#endif
    }
    Diff check(const Dense& d, const Input& a, const Input& b, const DevBuf& output, const void* ref) {
        Diff* dev = static_cast<Diff*>(result.base);
        HIP_CHECK(hipMemsetAsync(dev, 0xff, sizeof(Diff), stream));
        a.check(stream, &dev->a);
        b.check(stream, &dev->b);
        hipLaunchKernelGGL(compare_output, dim3(256), dim3(256), 0, stream,
                           static_cast<const unsigned*>(output.base), static_cast<const unsigned*>(ref),
                           unsigned(output.bytes/4), d.ldc, d.c0, d.shape.m, dev);
        HIP_CHECK(hipGetLastError());
        Diff host{};
        HIP_CHECK(hipMemcpyAsync(&host, dev, sizeof host, hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        return host;
    }

    int run(int index, int reps, int seed, const std::vector<int>& filter) {
        describe(index);
        std::fflush(stdout);
        const Dense& d = cases[index];
        const auto& sp = d.shape;
        const int n = d.n, k = sp.k;
        Input a(sp.m, k, k, 0, seed_for(true, index, sp.m, k, n, seed));
        Input b(n, d.ldb, k, d.b0, seed_for(false, index, sp.m, k, n, seed));
        DevBuf ref(GUARD2_BYTES + size_t(n)*d.ldc*sizeof(float)), out(ref.bytes);
        auto output = [&](DevBuf& buf) {
            HIP_CHECK(hipMemsetAsync(buf.base, 0xff, buf.bytes, stream));
            return static_cast<float*>(buf.base) + GUARD_WORDS + d.c0;
        };
        a.restore(stream);
        b.restore(stream);
        auto production = [&](float* y) { return production_gemm(h, sp, n, a.ptr, b.ptr, y, k, d.ldb, d.ldc); };
        const int status = production(output(ref));
        Diff base = check(d, a, b, ref, nullptr);
        if (status != kProdSuccess || !base.clean()) {
            std::fprintf(stderr, "reference rejected status=%d a=%u b=%u padding=%u nonfinite=%u\n",
                         status, base.a, base.b, base.padding, base.value);
            return 3;
        }
        float* y = output(out);
        double baseline = 0;
        if (reps) {
            const auto t = measure_median_ms(stream, start, stop, [&]{ return production(y); }, 1, reps, kProdSuccess);
            HIP_CHECK(t.hip_error);
            if (!t.ok || !check(d, a, b, out, ref.base).clean()) {
                std::fprintf(stderr, "production timing or repeatability failure status=%d\n", t.rb_status);
                return 3;
            }
            baseline = t.median_ms;
        }
        auto enumerate = [&](rocblas_int* ids, rocblas_int* count) {
            return get_solutions(h.roc, sp, n, a.ptr, b.ptr, y, k, d.ldb, d.ldc, ids, count);
        };
        rocblas_int count = 0;
        ROC_CHECK_FATAL(enumerate(nullptr, &count));
        if (count < 0) return 2;
        std::vector<rocblas_int> ids(count);
        if (count) ROC_CHECK_FATAL(enumerate(ids.data(), &count));
        if (count < 0 || size_t(count) > ids.size()) return 2;
        ids.resize(count);
        std::printf("default index=%d shape=%s solutions=%zu", index, sp.name, ids.size());
        if (reps) std::printf(" default_ms=%.6f", baseline);
        std::puts("");
        std::fflush(stdout);

        std::unordered_set<int> tested;
        int exact = 0, mismatch = 0, guard = 0, errors = 0, best_id = 0;
        double best_ms = 0;
        for (const int id : ids) {
            if ((!filter.empty() && !has_id(filter, id)) || !tested.insert(id).second) continue;
            output(out);
            auto call = [&] { return roc_solution_gemm(h.roc, sp, n, a.ptr, b.ptr, y, k, d.ldb, d.ldc, id); };
            int st = call();
            Diff diff = check(d, a, b, out, ref.base);
            double ms = 0;
            if (st == kRocSuccess && diff.clean() && reps) {
                const auto t = measure_median_ms(stream, start, stop, call, 1, reps, kRocSuccess);
                HIP_CHECK(t.hip_error);
                st = t.rb_status;
                ms = t.median_ms;
                diff = check(d, a, b, out, ref.base);
            }
            std::printf("solution index=%d shape=%s id=%d ", index, sp.name, id);
            if (diff.guard()) {
                ++guard;
                std::printf("status=guard_reject a=%u b=%u padding=%u rocblas_status=%d", diff.a, diff.b,
                            diff.padding, st);
                if (diff.a != UINT_MAX) a.restore(stream);
                if (diff.b != UINT_MAX) b.restore(stream);
            } else if (st != kRocSuccess) {
                ++errors;
                std::printf("status=error rocblas_status=%d", st);
            } else if (!diff.clean()) {
                ++mismatch;
                const unsigned j = diff.value - GUARD_WORDS;
                std::printf("status=mismatch row=%u col=%u", j/d.ldc, j%d.ldc - d.c0);
            } else {
                std::printf("status=exact");
                if (reps) std::printf(" ms=%.6f gain=%.3f", ms, ms > 0 ? baseline/ms : 0);
                if (!exact || ms < best_ms) { best_id = id; best_ms = ms; }
                ++exact;
            }
            std::puts("");
            std::fflush(stdout);
        }
        const size_t missing = filter.empty() ? 0 : filter.size() - tested.size();
        std::printf("summary index=%d shape=%s tested=%zu exact=%d mismatch=%d guard_rejected=%d errors=%d missing=%zu",
                    index, sp.name, tested.size(), exact, mismatch, guard, errors, missing);
        if (reps && exact)
            std::printf(" best=%d ms=%.6f default_ms=%.6f gain=%.3f", best_id, best_ms, baseline,
                        best_ms > 0 ? baseline/best_ms : 0);
        std::puts("");
        std::fflush(stdout);
        return !filter.empty() && size_t(exact) != filter.size() ? 5 : 0;
    }
};

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--list") == 0) {
        for (int i = 0; i < case_count; ++i) describe(i);
        return 0;
    }
    int device, first, last, reps, seed;
    std::vector<int> filter;
    std::string err;
    if ((argc != 6 && argc != 7) || !parse_int_strict(argv[1], device) || device < 0 ||
        !parse_int_strict(argv[2], first) || first < 0 || !parse_int_strict(argv[3], last) ||
        last < first || last >= case_count || !parse_int_strict(argv[4], reps) || reps < 0 || reps > 1000 ||
        !parse_int_strict(argv[5], seed) || seed < 0 ||
        (argc == 7 && !parse_int_list(argv[6], filter, INT_MIN, INT_MAX, err))) {
        std::fprintf(stderr, "Usage: %s --list | DEVICE FIRST LAST REPS SEED [SIGNED_ID_LIST]\n"
                     "Inclusive case indices 0..%d, reps 0..1000 (0 checks only), seed >= 0. %s\n",
                     argv[0], case_count - 1, err.c_str());
        return 2;
    }
    HIP_CHECK(hipSetDevice(device));
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, device));
    if (std::string(prop.gcnArchName).substr(0, std::strcspn(prop.gcnArchName, ":")) != "gfx906") {
        std::fprintf(stderr, "expected gfx906, got %s\n", prop.gcnArchName);
        return 2;
    }
    char ver[128]{};
    ROC_CHECK_FATAL(rocblas_get_version_string(ver, sizeof ver));
    std::printf("meta device=%d arch=%s rocblas=%s first=%d last=%d reps=%d seed=%d",
                device, prop.gcnArchName, ver, first, last, reps, seed);
#if defined(hipblasVersionMajor) && defined(hipblasVersionMinor) && defined(hipblasVersionPatch)
    std::printf(" hipblas=%d.%d.%d", hipblasVersionMajor, hipblasVersionMinor, hipblasVersionPatch);
#endif
    std::puts("");
    Probe probe(reps);
    int rc = 0;
    for (int i = first; i <= last; ++i) {
        const int r = probe.run(i, reps, seed, filter);
        if (r == 5) rc = 5;
        else if (r) return r;
    }
    return rc;
}
