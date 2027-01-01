#!/usr/bin/env python3
r"""Screen the MI50 prompt projections without building or loading the model.

python3 tools/mi50_chunk14.py --selected --emit /tmp/chunk14.cu
hipcc -O3 -std=c++17 -x hip --offload-arch=gfx906 -DSTRATA_USE_HIP=1 \
    -DSTRATA_EXPERIMENTAL_GFX906=1 -Iengine/include/strata/hip_compat \
    -Iengine/include -Iengine/third_party/ggml /tmp/chunk14.cu -o /tmp/chunk14
/tmp/chunk14 0

The light kernels consume the same synthetic Q8 rows in every trial. The tile
kernels read F32 and F16. Each trial compares all bytes before timing the
projection, including skipped rows and the guard after the output.
In --banks output, current is the original perf14a interleaved layout
and 8x512p is the planar layout selected for perf14b.
"""
import argparse
from pathlib import Path

if __package__:
    from .mi50_gpu11_tune import PRELUDE, part
else:
    from mi50_gpu11_tune import PRELUDE, part


def selected(cu):
    """Run the actual MI50 dispatches. Falling through to generic kernels is an error."""
    dispatch = "\n".join((
        part(cu, "template <int T, bool GU, int RM>\nvoid launch_set_tile(", "#endif"),
        "#endif\n    std::abort();\n}",
        part(cu, "struct LightBuf {", "std::mutex g_lmu"),
        part(cu, "template <int T, bool GU>\nvoid launch_light(", "#endif"),
        "#endif\n    std::abort();\n}",
    ))
    return dispatch + r"""
template<int T, bool GU>
void deployed(SetArgs a, const int8_t* xq, const float* xd) {
    if (a.max_rows <= kLightRows) {
        LightBuf buf{};
        buf.q = const_cast<int8_t*>(xq); buf.d = const_cast<float*>(xd);
        launch_light<T,GU>(a,buf,nullptr);
    } else {
        const int cols = GU ? a.n_ff : a.n_embd;
        launch_set_tile<T,GU,32>(a,dim3(1,cols/BN,a.n_exp),nullptr);
    }
}
"""


def source(root, lds=False, final=False, banks=False):
    folder = root / "engine/src/dsv41_mi50"
    cu = (folder / "ds4_iq.cu").read_text(encoding="utf-8")
    header = (folder / "ds4_iq.cuh").read_text(encoding="utf-8")
    launch = (folder / "ds4_launch.h").read_text(encoding="utf-8")
    experts = (folder / "ds4_iq_hip_mi50.inc").read_text(encoding="utf-8")
    prompt = (folder / "ds4_iq_hip_prompt.inc").read_text(encoding="utf-8")
    return "\n".join((
        *cu.splitlines()[:2], launch.replace("#pragma once", ""), PRELUDE,
        part(header, "constexpr int kQ5_K =", "/// The trellis types"),
        part(header, "struct SetArgs {", "bool set_gate_up("),
        part(cu, "constexpr int kWarps =", "// (b: the block"),
        part(cu, "template <int T>\n__device__ __forceinline__ float sub_dot(", "the token kernels' faster decode"),
        part(cu, "__device__ __forceinline__ float swiglu(", "__device__ __forceinline__ bool group("),
        part(cu, "constexpr int BM =", "\n"), part(cu, "constexpr int kLightRows =", "\n"),
        experts[:experts.index("template <int T, int NE, int NT =")], "}", prompt,
        f"#define FINAL {int(final)}", f"#define STAGED {int(lds or banks)}", f"#define BANKS {int(banks)}",
        selected(cu) if final else "", RUNNER,
    ))


RUNNER = r"""
#define OK(expr) do { hipError_t rc = (expr); if (rc != hipSuccess) { \
    std::fprintf(stderr,"%s: %s\n",#expr,hipGetErrorString(rc)); std::exit(1); } } while (0)
using namespace mi50_iq;
constexpr int N = 8, Rows = 256;
template<class T>
T* upload(const std::vector<T>& src) {
    T* dev = nullptr;
    OK(hipMalloc(&dev, src.size() * sizeof(T)));
    OK(hipMemcpy(dev, src.data(), src.size() * sizeof(T), hipMemcpyHostToDevice));
    return dev;
}
template<int T, bool GU, int Width, int NT = kThreads, bool Select = false>
void launch(SetArgs a, const int8_t* xq, const float* xd) {
    constexpr int cols = GU ? kFf : kDim;
    if constexpr (Width <= 16) {
        strata_ds4_launch(prompt_light<T,GU,Width,NT,Select>, dim3(cols/(NT/32),N), NT, 0, nullptr, a, xq, xd);
    } else {
        strata_ds4_launch(prompt_tile<T,GU,Width>, dim3(1,cols/BN,N), kThreads, 0, nullptr, a);
    }
}
#if STAGED
template<int T, bool GU, int Width, int NT = kThreads>
void lds(SetArgs a, const int8_t* xq, const float* xd) {
    constexpr int cols = GU ? kFf : kDim;
    strata_ds4_launch(prompt_light<T,GU,Width,NT,false,PromptQ8::Interleaved>, dim3(cols/(NT/32),N), NT, 0, nullptr, a, xq, xd);
}
#endif
#if BANKS
template<int T, bool GU, int Width, int NT>
void planes(SetArgs a, const int8_t* xq, const float* xd) {
    static_assert(!GU);
    strata_ds4_launch(prompt_light<T,GU,Width,NT,false,PromptQ8::Planar>, dim3(kDim/(NT/32),N), NT, 0, nullptr, a, xq, xd);
}
#endif
struct Trial {
    const char* name;
    void (*run)(SetArgs,const int8_t*,const float*);
    std::vector<float> times;
};
template<int T, bool GU>
void screen(int samples, int launches) {
    constexpr int K = GU ? kDim : kFf, cols = GU ? kFf : kDim;
    constexpr int size = Rows * cols * (GU ? 2 : 4) + 128;
    const size_t matrix = row_bytes_t<T>(K) * cols, blob = matrix * (GU ? 2 : 1);
    std::mt19937 rng(1214 + T);
    std::vector<uint8_t> weights(N * blob);
    for (auto& b : weights) b = rng();
    for (size_t j = 0; j < weights.size(); j += Ty<T>::B) {
        uint16_t scale = 0xc00 + rng() % 768;
        std::memcpy(&weights[j + (GU ? 0 : 108)], &scale, 2);
    }
    SetArgs a{};
    a.wbase = upload(weights); a.stride = blob; a.tr[1] = matrix;
    a.n_embd = kDim; a.n_ff = kFf; a.n_exp = N; a.row0 = 19; a.limit = 10.f;
    a.ldx = K; a.ldo = cols; a.skip_le = 16;
    std::vector<uintptr_t> addresses;
    for (int i = 0; i < N; ++i) addresses.push_back(reinterpret_cast<uintptr_t>(a.wbase + i * blob));
    auto* lut = upload(addresses);
    std::vector<int8_t> q(N * kLightRows * K);
    std::vector<float> d(q.size() / 32), x(Rows * K);
    std::vector<uint16_t> h(Rows * K);
    std::vector<int> idx(Rows);
    for (auto& v : q) v = (int)(rng() % 255) - 127;
    for (auto& v : d) v = (1 + rng() % 255) * (1.f / 32768);
    for (auto& v : x) v = ((int)(rng() % 8192) - 4096) * (1.f / 4096);
    for (auto& v : h) v = (rng() & 0x8000) | (0x3000 + rng() % 1024);
    for (auto& v : idx) v = rng() % Rows;
    auto* xq = upload(q); auto* xd = upload(d);
    a.xf = upload(x); a.xh = upload(h); a.idx = upload(idx);
    uint8_t* dst;
    OK(hipMalloc(&dst,size));
    a.h = reinterpret_cast<uint16_t*>(dst); a.y = reinterpret_cast<float*>(dst);
    hipEvent_t start,stop;
    OK(hipEventCreate(&start)); OK(hipEventCreate(&stop));
    const int groups[][N] = {{0,1,1,2,2,3,3,4}, {1,2,4,5,6,6,7,8}, {0,2,3,4,6,10,13,16},
                             {8,9,10,11,12,13,15,16}, {0,16,17,18,19,20,21,23}, {17,18,19,20,21,22,23,24},
                             {0,16,17,18,23,24,27,32}};
    for (const auto& rows : groups) {
        if (STAGED && rows[N-1] > 16) continue;
        std::vector<int> bounds{a.row0};
        for (int r : rows) bounds.push_back(bounds.back() + r);
        a.max_rows = rows[N-1]; a.bounds = upload(bounds);
        a.skip_ge = a.max_rows > 24 ? 24 : 0;
        std::vector<Trial> cases;
        if (a.max_rows <= 16) {
#if FINAL
            cases = {{"ref",launch<T,GU,8>,{}}, {"deployed",deployed<T,GU>,{}}};
#elif BANKS
            cases = {{"ref",launch<T,GU,8>,{}}, {"current",lds<T,GU,8,512>,{}},
                     {"8x1024",lds<T,GU,8,1024>,{}}, {"16x512",lds<T,GU,16,512>,{}},
                     {"16x1024",lds<T,GU,16,1024>,{}}, {"8x512p",planes<T,GU,8,512>,{}},
                     {"8x1024p",planes<T,GU,8,1024>,{}}, {"16x512p",planes<T,GU,16,512>,{}},
                     {"16x1024p",planes<T,GU,16,1024>,{}}};
#elif STAGED
            cases = {{"ref",launch<T,GU,8>,{}}, {"4x256",lds<T,GU,4>,{}},
                     {"8x256",lds<T,GU,8>,{}}, {"4x512",lds<T,GU,4,512>,{}},
                     {"8x512",lds<T,GU,8,512>,{}}};
#else
            cases = {{"ref",launch<T,GU,8>,{}}, {"8x128",launch<T,GU,8,128>,{}},
                     {"16x256",launch<T,GU,16>,{}}, {"16x128",launch<T,GU,16,128>,{}}};
            if constexpr (GU) {
                cases.push_back({"8x256s",launch<T,GU,8,256,true>,{}});
                cases.push_back({"16x256s",launch<T,GU,16,256,true>,{}});
            }
#endif
        } else {
#if FINAL
            cases = {{"ref",launch<T,GU,32>,{}}, {"deployed",deployed<T,GU>,{}}};
#else
            cases = {{"ref",launch<T,GU,32>,{}}, {"24",launch<T,GU,24>,{}}};
#endif
        }
        std::vector<uint8_t> ref(size), out(size);
        for (int indirect = 0; indirect < 2; ++indirect) {
            a.blobs = indirect ? reinterpret_cast<const uint8_t* const*>(lut) : nullptr;
            a.stride = indirect ? 0 : blob;
            for (auto& test : cases) {
                OK(hipMemset(dst,0xff,size));
                test.run(a,xq,xd); OK(hipGetLastError());
                OK(hipMemcpy(out.data(),dst,size,hipMemcpyDeviceToHost));
                if (!indirect && &test == cases.data()) {
                    ref = out;
                    constexpr int element = GU ? 2 : 4;
                    for (int i = 0; i <= N; ++i) {
                        const int count = i < N ? rows[i] : 0;
                        const bool live = count && (a.max_rows <= 16 ||
                                          (count > 16 && (!a.skip_ge || count < a.skip_ge)));
                        int begin = (bounds[i] - a.row0) * cols * element;
                        int end = i < N ? begin + count * cols * element : size;
                        for (int j = begin; j < end; j += element) {
                            uint32_t word = 0;
                            std::memcpy(&word, &out[j], element);
                            uint32_t mask = GU ? 0x7c00u : 0x7f800000u;
                            if (live ? (word & mask) == mask : word != (GU ? 0xffffu : 0xffffffffu)) {
                                std::fprintf(stderr,"bad reference T=%d rows=%d byte=%d\n",T,a.max_rows,j);
                                std::exit(2);
                            }
                        }
                    }
                }
                if (out != ref) {
                    std::fprintf(stderr,"mismatch T=%d rows=%d %s indirect=%d byte=%zu\n",
                                 T,a.max_rows,test.name,indirect,
                                 size_t(std::mismatch(out.begin(),out.end(),ref.begin()).first - out.begin()));
                    std::exit(2);
                }
            }
        }
        a.blobs = nullptr; a.stride = blob;
        for (int round = 0; round < samples; ++round) {
            for (size_t j = 0; j < cases.size(); ++j) {
                auto& test = cases[(round+j)%cases.size()];
                OK(hipEventRecord(start));
                for (int i = 0; i < launches; ++i) test.run(a,xq,xd);
                OK(hipEventRecord(stop)); OK(hipEventSynchronize(stop));
                float ms; OK(hipEventElapsedTime(&ms,start,stop));
                test.times.push_back(ms * 1000.f / launches);
            }
        }
        std::printf("T=%d max=%d rows=%d us",T,a.max_rows,bounds.back() - a.row0);
        for (auto& test : cases) {
            std::sort(test.times.begin(),test.times.end());
            std::printf(" %s=%.2f",test.name,test.times[samples/2]);
        }
        std::puts(""); std::fflush(stdout);
        OK(hipFree(const_cast<int*>(a.bounds)));
    }
    OK(hipEventDestroy(start)); OK(hipEventDestroy(stop));
    OK(hipFree(const_cast<uint8_t*>(a.wbase))); OK(hipFree(lut)); OK(hipFree(xq)); OK(hipFree(xd));
    OK(hipFree(const_cast<float*>(a.xf))); OK(hipFree(const_cast<uint16_t*>(a.xh)));
    OK(hipFree(const_cast<int*>(a.idx))); OK(hipFree(dst));
}
}
int main(int argc,char** argv) {
#if FINAL
    setenv("DS4_MI50_TILES", "3", 1); setenv("DS4_MI50_PROMPT", "3", 1);
    setenv("DS4_MI50_PROMPT14", "3", 1);
#endif
    OK(hipSetDevice(argc > 1 ? std::atoi(argv[1]) : 0));
    int samples = argc > 2 ? std::atoi(argv[2]) : 7, launches = argc > 3 ? std::atoi(argv[3]) : 8;
    if (samples < 1 || launches < 1) return 1;
#if !BANKS
    screen<kIQ2_XXS,true>(samples,launches);
    screen<kIQ2_XS,true>(samples,launches);
#endif
    screen<kQ3_K,false>(samples,launches);
    std::puts("chunk14 exact");
}
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--emit", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--lds", action="store_true", help="screen cooperative staging of Q8 activations")
    mode.add_argument("--selected", action="store_true", help="compare selected launches against the original kernels")
    mode.add_argument("--banks", action="store_true", help="screen Q3_K activation layouts and block widths")
    args = parser.parse_args()
    args.emit.write_text(source(args.root, args.lds, args.selected, args.banks), encoding="utf-8")
