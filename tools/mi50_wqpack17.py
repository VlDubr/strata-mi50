#!/usr/bin/env python3
"""Emit a stand-alone gfx906 check for the device-only WQ_B layout.

python3 tools/mi50_wqpack17.py --emit /tmp/wqpack17.cu
hipcc -std=c++17 -O3 -x hip --offload-arch=gfx906 -DSTRATA_USE_HIP=1 \
    -DSTRATA_EXPERIMENTAL_GFX906=1 -Iengine/include/strata/hip_compat \
    -Iengine/include -Iengine/third_party/ggml /tmp/wqpack17.cu -o /tmp/wqpack17
/tmp/wqpack17 0 1214
"""
import argparse
from pathlib import Path

if __package__:
    from . import mi50_gemv12 as base
else:
    import mi50_gemv12 as base


def source(engine):
    folder = engine / "src/dsv41_mi50"
    cu = (folder / "ds4_iq.cu").read_text(encoding="utf-8")
    numeric = (folder / "ds4_numerics.cuh").read_text(encoding="utf-8")
    prefix = base.source(engine, selected=True).split("struct Trial {", 1)[0]
    start = numeric.index("namespace strata::ds4 {")
    end = numeric.index("/// An E4M3", start)
    prefix = prefix.replace("namespace {", numeric[start:end] + "}\nnamespace {", 1)
    start = cu.index("template <int T>\n__global__ void __launch_bounds__(kThreads) dq_rows_kernel2")
    end = cu.index("\n}", start) + 2
    return "\n".join((
        "#include <type_traits>", prefix, cu[start:end],
        (folder / "ds4_sub8_hip.inc").read_text(encoding="utf-8"),
        (folder / "ds4_wqpack17.inc").read_text(encoding="utf-8"),
        CHECK,
    ))


CHECK = r"""
constexpr int rows = 32768, cols = 1280, stride = 880, tile = 6528, pad = 256;
constexpr size_t bytes = size_t(rows) * stride;

void fill(std::vector<uint8_t>& raw, std::mt19937& rng, unsigned mode) {
    for (size_t j = pad; j < raw.size() - pad; j += 4) {
        uint32_t v = rng();
        std::memcpy(raw.data() + j, &v, 4);
    }
    const uint16_t edge[] = {0, 0x8000, 1, 0x8001, 0x03ff, 0x0400, 0x3000, 0x1400, 0x7bff, 0xfbff};
    for (size_t j = pad; j < raw.size() - pad; j += 176) {
        uint16_t vals[2];
        for (auto& x : vals) x = mode == 1 ? edge[rng() % 10] : uint16_t(0x0400 + rng() % 0x2400);
        std::memcpy(raw.data() + j, vals, 4);
        if (mode == 2) std::memset(raw.data() + j + 4, rng() % 2 ? 0xff : 0, 12);
    }
}

template<class T>
void same(const std::vector<T>& a, const std::vector<T>& b, const char* name, int t) {
    const auto p = std::mismatch(a.begin(), a.end(), b.begin());
    if (p.first != a.end()) {
        std::fprintf(stderr, "%s case %d first mismatch at %zu: %x %x\n",
                     name, t, size_t(p.first - a.begin()), unsigned(*p.first), unsigned(*p.second));
        std::exit(2);
    }
}

// Compare every column class, including the two sub8 kernels, with the
// unmodified generic Q5_K kernel. Leave a guard between output columns.
template<int NC>
void vector_check(int t, const uint8_t* src, const uint8_t* packed, std::mt19937& rng) {
    std::vector<int8_t> xq(cols * t);
    std::vector<int16_t> xs(cols * t / 16);
    std::vector<float> xd(cols * t / 32);
    for (auto& v : xq) v = int8_t(rng());
    for (auto& v : xd) v = (1 + rng() % 1000) * 0.0000237f;
    for (size_t i = 0; i < xs.size(); ++i)
        xs[i] = std::accumulate(&xq[i * 16], &xq[i * 16] + 16, 0);
    Jobs jobs{};
    MvJob& b = jobs.j[0];
    b.type = kQ5_K;
    b.k = cols;
    b.n = rows;
    b.ld = stride;
    b.ncol = t;
    b.ycs = rows + 32;
    auto* q = upload(xq);
    auto* d = upload(xd);
    auto* sums = upload(xs);
    b.xq = q;
    b.xd = d;
    b.xs = sums;
    std::vector<uint32_t> ref(2 * pad + t * b.ycs, 0xffffffffu), got(ref.size());
    auto* y = upload(ref);
    b.y = reinterpret_cast<float*>(y + pad);
    for (int i = 0; i < 2; ++i) {
        b.w = i == 0 ? src : packed;
        check(hipMemset(y, 0xff, ref.size() * 4));
        if (i == 0) mv_kernel<kQ5_K, NC><<<rows / 8, 256>>>(jobs);
        else if (!mi50_wqpack17::mv(jobs, 1, t, nullptr)) std::exit(3);
        check(hipGetLastError());
        check(hipMemcpy(got.data(), y, got.size() * 4, hipMemcpyDeviceToHost));
        if (i == 0) {
            for (size_t p = 0; p < got.size(); ++p) {
                const bool guard = p < pad || p >= got.size() - pad || (p - pad) % b.ycs >= rows;
                if (guard ? got[p] != 0xffffffffu : (got[p] & 0x7f800000u) == 0x7f800000u) std::exit(4);
            }
            ref = got;
        } else same(ref, got, "GEMV", t);
    }
    check(hipFree(y));
    check(hipFree(sums));
    check(hipFree(d));
    check(hipFree(q));
}

void verify(unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> input(bytes + 2 * pad, 0x55), copy(input.size());
    auto* raw = upload(input);
    auto* device = upload(input);
    std::vector<uint16_t> ref(2 * pad + tile * cols, 0xa5a5), got(ref.size());
    auto* y = upload(ref);
    int count = 0;
    for (int pat = 0; pat < 3; ++pat) {
        fill(input, rng, pat);
        check(hipMemcpy(raw, input.data(), input.size(), hipMemcpyHostToDevice));
        check(hipMemcpy(device, raw, input.size(), hipMemcpyDeviceToDevice));
        mi50_wqpack17::repack<<<rows / 8, 320>>>(reinterpret_cast<uint4*>(device + pad));
        check(hipGetLastError());
        for (int off = 0; off < rows; off += tile) {
            const int n = std::min(tile, rows - off);
            for (int bf16 = 0; bf16 < 2; ++bf16) {
                const auto* src = device + pad + off * stride;
                for (int v = 0; v < 2; ++v) {
                    check(hipMemset(y, 0xa5, got.size() * 2));
                    if (v == 0)
                        dq_rows_kernel2<kQ5_K><<<(n * 40 + 255) / 256, 256>>>(
                            raw + pad + off * stride, stride, cols, n, y + pad, bf16);
                    else {
                        check(hipMemset(y + pad, 0x5a, n * cols * 2));
                        if (bf16) mi50_wqpack17::expand<true><<<n / 4, 160>>>(src, y + pad);
                        else mi50_wqpack17::expand<false><<<n / 4, 160>>>(src, y + pad);
                    }
                    check(hipGetLastError());
                    check(hipMemcpy(got.data(), y, got.size() * 2, hipMemcpyDeviceToHost));
                    if (!v) {
                        for (size_t p = 0; p < ref.size(); ++p)
                            if ((p < pad || p >= pad + n * cols) && got[p] != 0xa5a5) std::exit(5);
                        ref = got;
                    } else same(ref, got, bf16 ? "BF16" : "F16", off);
                }
                ++count;
            }
        }
        if (!pat) {
            for (int t = 1; t <= 16; ++t) {
                if (t == 1) vector_check<1>(t, raw + pad, device + pad, rng);
                else if (t == 2) vector_check<2>(t, raw + pad, device + pad, rng);
                else if (t <= 4) vector_check<4>(t, raw + pad, device + pad, rng);
                else if (t <= 6) vector_check<6>(t, raw + pad, device + pad, rng);
                else if (t <= 8) vector_check<8>(t, raw + pad, device + pad, rng);
                else vector_check<16>(t, raw + pad, device + pad, rng);
            }
        }
        check(hipMemcpy(copy.data(), raw, input.size(), hipMemcpyDeviceToHost));
        same(input, copy, "input", pat);
        check(hipMemcpy(copy.data(), device, input.size(), hipMemcpyDeviceToHost));
        for (size_t i = 0; i < pad; ++i)
            if (copy[i] != 0x55 || copy[copy.size() - 1 - i] != 0x55) std::exit(6);
    }
    std::printf("PASS wqpack17 GEMV=16 tiles=%d F16+BF16 exact guards intact\n", count);
    check(hipFree(y));
    check(hipFree(raw));
    check(hipFree(device));
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    const int gpu = std::atoi(argv[1]);
    const unsigned seed = unsigned(std::strtoul(argv[2], nullptr, 10));
    check(hipSetDevice(gpu));
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, gpu));
    if (std::strncmp(prop.gcnArchName, "gfx906", 6) ||
        (prop.gcnArchName[6] && prop.gcnArchName[6] != ':') || prop.warpSize != 64) return 1;
    std::printf("%s GPU=%d seed=%u\n", prop.gcnArchName, gpu, seed);
    verify(seed);
    return 0;
}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", required=True, type=Path)
    args = parser.parse_args()
    with args.emit.open("x", encoding="utf-8", newline="\n") as out:
        out.write(source(Path(__file__).resolve().parents[1] / "engine"))
