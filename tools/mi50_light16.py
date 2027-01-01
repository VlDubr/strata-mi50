#!/usr/bin/env python3
"""Emit a stand-alone gfx906 Q8 parity and timing probe for cold prefill.

python3 tools/mi50_light16.py --emit build/light16.cu
hipcc -O3 -std=c++17 -x hip --offload-arch=gfx906 -DSTRATA_USE_HIP=1 \
    -Iengine/include/strata/hip_compat -Iengine/include build/light16.cu -o build/light16
build/light16 0
"""
import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"


def part(text, first, after):
    begin = text.index(first)
    return text[begin:text.index(after, begin)]


def source():
    cu = (ROOT / "ds4_iq.cu").read_text(encoding="utf-8")
    arg = (ROOT / "ds4_iq.cuh").read_text(encoding="utf-8")
    header = (ROOT / "ds4_prompt_meta16.hpp").read_text(encoding="utf-8")
    launch = (ROOT / "ds4_launch.h").read_text(encoding="utf-8")
    return "\n".join((
        *cu.splitlines()[:2], launch.replace("#pragma once", ""), header.replace("#pragma once", ""), PRE,
        part(arg, "struct SetArgs {", "bool set_gate_up("),
        part(cu, "constexpr int kLightRows =", "// grid (n_ff / 8 or n_embd / 8"),
        part(cu, "struct LightBuf {", "std::mutex g_lmu"),
        "void run(SetArgs a, bool gu, LightBuf* b, prompt::Light16View light) {",
        "    if (light.rows && !light.count) return;",
        "    cudaStream_t s = nullptr; const int K = gu ? a.n_embd : a.n_ff;",
        part(cu, "    const dim3 gq((unsigned) ((K / 32", "    if (gu) {"), "}", MAIN,
    ))


PRE = r"""
#include <cuda_fp16.h>
#include <random>
#include <cstring>
using namespace strata::ds4;
constexpr int kWarps = 8, kThreads = 256;
#define OK(expr) do { hipError_t rc = (expr); if (rc != hipSuccess) { \
    std::fprintf(stderr,"%s: %s\n",#expr,hipGetErrorString(rc)); std::exit(1); } } while (0)
"""

MAIN = r"""
template<typename T> T* device(size_t count) {
    T* p = nullptr;
    OK(hipMalloc(&p, count * sizeof(T)));
    return p;
}
template<typename T> T* upload(const std::vector<T>& src) {
    T* p = device<T>(src.size());
    OK(hipMemcpy(p, src.data(), src.size() * sizeof(T), hipMemcpyHostToDevice));
    return p;
}
void check(bool gu, const std::vector<int>& counts) {
    std::mt19937 rng(1214);
    constexpr int first = 5, pad = 128;
    SetArgs a{};
    a.n_embd = 5120; a.n_ff = 2304; a.n_exp = (int) counts.size();
    const int K = gu ? a.n_embd : a.n_ff;
    a.ldx = K + 32;
    std::vector<int> bounds{51,51,58,77,83,85};
    a.row0 = bounds.back();
    for (int n : counts) bounds.push_back(bounds.back() + n);
    const int nrow = bounds.back() - a.row0;
    std::vector<int> idx(nrow);
    for (int& v : idx) v = rng() % nrow;
    std::vector<uint16_t> half((size_t) nrow * a.ldx);
    std::vector<float> x(half.size());
    for (size_t i = 0; i < x.size(); ++i) {
        half[i] = i < 32 ? 0 : (rng() & 0x8000u) | (rng() % 0x4800u);
        x[i] = i < 32 ? 0.f : float(int(rng()%10000)-5000) / 811.f;
    }
    a.xf = upload(x); a.xh = upload(half); a.idx = upload(idx);
    auto* all = upload(bounds);
    a.bounds = all + first;
    // Include a preceding group of resident experts. The streamed slice
    // starts in a partially occupied Q8 packet, with a nonzero row0 and q0.
    std::vector<int> packet(32768);
    std::copy(bounds.begin()+first, bounds.end(), packet.begin());
    int* table = device<int>(packet.size());
    prompt::LayerMeta meta;
    meta.words = counts.size() + 1;
    prompt::Light16Map map;
    map.append(meta,packet.data(),table,packet.size(),bounds,first,counts.size());
    auto light = map.slice(first,first+a.n_exp);
    if (!light.rows) std::abort();
    OK(hipMemcpy(table, packet.data(), meta.words * sizeof(int), hipMemcpyHostToDevice));
    const size_t size = (size_t) a.n_exp * kLightRows * K;
    LightBuf b{device<int8_t>(size+pad), device<float>(size/32+pad), size};
    std::vector<int8_t> bytes[2];
    for (int i = 0; i < 2; ++i) {
        OK(hipMemset(b.q,0x55,size+pad));
        OK(hipMemset(b.d,0xa7,size/8+pad));
        run(a,gu,&b,i ? light : prompt::Light16View{});
        OK(hipGetLastError());
        bytes[i].resize(size+size/8+2*pad);
        OK(hipMemcpy(bytes[i].data(),b.q,size+pad,hipMemcpyDeviceToHost));
        OK(hipMemcpy(bytes[i].data()+size+pad,b.d,size/8+pad,hipMemcpyDeviceToHost));
    }
    if (bytes[0] != bytes[1]) { std::fprintf(stderr,"light16 mismatch\n"); std::exit(2); }
    hipEvent_t start, stop;
    OK(hipEventCreate(&start)); OK(hipEventCreate(&stop));
    std::vector<float> times[2];
    constexpr int rounds = 64;
    for (int j = 0; j < 20; ++j) {
        int i = (j ^ (j >> 1)) & 1;
        const auto mode = i ? light : prompt::Light16View{};
        OK(hipEventRecord(start,nullptr));
        for (int k = 0; k < rounds; ++k) run(a,gu,&b,mode);
        OK(hipEventRecord(stop,nullptr)); OK(hipEventSynchronize(stop));
        float ms = 0; OK(hipEventElapsedTime(&ms,start,stop));
        if (j >= 2) times[i].push_back(ms * 1000 / rounds);
    }
    for (auto& t : times) std::sort(t.begin(), t.end());
    std::printf("light16 %s n=%d rows=%d/%d old=%.2fus compact=%.2fus exact\n",
                gu ? "gate" : "down",a.n_exp,light.count,a.n_exp*16,times[0][4],times[1][4]);
    OK(hipEventDestroy(start)); OK(hipEventDestroy(stop));
    for (auto p : { (const void*)a.xf, (const void*)a.xh, (const void*)a.idx,
                    (const void*)all, (const void*)table, (const void*)b.q, (const void*)b.d })
        OK(hipFree(const_cast<void*>(p)));
}
int main(int argc, char** argv) {
    OK(hipSetDevice(argc > 1 ? std::atoi(argv[1]) : 0));
    for (bool gu : {true,false}) {
        check(gu,{0,1,16,17,18,19,23,24});
        check(gu,{0,17,23,24});
        check(gu,{8,9,10,11,12,13,15,16});
        std::vector<int> mixed;
        for (int i=0; i<5; ++i)
            for (int n : {0,0,1,2,4,8,9,12,14,16,17,23,24}) mixed.push_back(n);
        check(gu,mixed);
        check(gu,std::vector<int>(48,16));
    }
}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", required=True, type=Path)
    args = parser.parse_args()
    args.emit.parent.mkdir(parents=True, exist_ok=True)
    args.emit.write_bytes(source().encode("utf-8"))
