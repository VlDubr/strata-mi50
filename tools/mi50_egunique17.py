#!/usr/bin/env python3
"""Emit the MI50 IQ4_NL Engram parity probe. Compile with hipcc -O3 -std=c++17
--offload-arch=gfx906 -DSTRATA_USE_HIP=1 -DSTRATA_EXPERIMENTAL_GFX906=1
-Iengine/include/strata/hip_compat -Iengine/include -lhipblas. Run with the device number.
"""
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"


def between(text, first, after):
    i = text.index(first)
    return text[i:text.index(after, i)]


def emit():
    kernels = (ROOT / "ds4_kernels.cu").read_text(encoding="utf-8")
    exl = (ROOT / "vendor/exl3.cu").read_text(encoding="utf-8")
    host = (ROOT / "ds4_egunique17.hpp").read_text(encoding="utf-8")
    return "\n".join([
        PREAMBLE, host.replace("#pragma once", ""),
        between(kernels, "__device__ __forceinline__ float warp_sum(", "__device__ __forceinline__ float warp_max("),
        between(kernels, "__device__ float block_sum(", "\n}\n") + "\n}",
        between(kernels, "__device__ __constant__ int8_t kIq4nl", "__global__ void engram_dequant_kernel"),
        between(kernels, "__device__ __forceinline__ void engram_gate_row(", "__global__ void gather_kernel("),
        between(exl, "__global__ void rows_f16_kernel(", "\n}\n") + "\n}",
        # Keep the original IQ4_NL branch. Other formats require separate codebooks.
        between(kernels, "__global__ void engram_dequant_tok_kernel(", "    const uint8_t* scales ="),
        between(kernels[kernels.index("__global__ void engram_dequant_tok_kernel("):],
                "    if (fmt == 2)", "        return;") + "    }\n}",
        DRIVER,
    ])


PREAMBLE = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>
"""

DRIVER = r"""
#define CHECK(x) do { if ((x) != 0) { fprintf(stderr,"GPU failure at %d: %s\n",__LINE__,#x); exit(2); } } while (0)
constexpr int D=5120, H=4, X=6144, Y=25600, stride=6336, tile=1280;
template <class T> struct Vec {
    T* p{};
    explicit Vec(size_t count) { CHECK(cudaMalloc((void**)&p,count*sizeof(T))); }
    ~Vec() { CHECK(cudaFree(p)); }
    Vec(const Vec&)=delete;
};
__global__ void seed_f32(float* p,int n,int seed) {
    for(int i=blockDim.x*blockIdx.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) {
        const unsigned u=(i+seed)*2654435761u;
        p[i]=((int)(u>>19)-4096)*0.00006103515625f;
    }
}
__global__ void seed_tile(uint16_t* p) {
    for(int i=blockDim.x*blockIdx.x+threadIdx.x;i<X*Y;i+=gridDim.x*blockDim.x) {
        const unsigned u=(i+123u)*2246822519u;
        p[i]=(u>>31)*32768u+0x1000u+((u>>12)&0xfffu);
    }
}
template<class T>
__global__ void compare(const T* all, const T* batch, int cols, int first, int count,
                         const uint8_t* src, unsigned* first_bad, bool reverse) {
    const int row=blockIdx.y;
    int pos=row;
    if(src && reverse) pos=*(const uint16_t*)(src+(first+row)*stride+6334);
    if(src && !reverse) pos=*(const uint16_t*)(src+row*stride+6332)-first;
    if(!reverse && (pos<0 || pos>=count)) return;
    for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<cols;j+=gridDim.x*blockDim.x) {
        const int from=(reverse?pos:row)*cols+j, to=(reverse?row:pos)*cols+j;
        if(all[from]!=batch[to]) atomicMin(first_bad,(unsigned)from);
    }
}

void project(cublasHandle_t h, const uint16_t* w, const uint16_t* x, float* y, int rows) {
    float a=1,b=0;
    for(int c=0;c<Y;c+=tile) for(int r=0;r<rows;r+=256) {
        CHECK(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,tile,256,X,&a,w+c*X,CUDA_R_16F,X,x+r*X,
                           CUDA_R_16F,X,&b,y+r*Y+c,CUDA_R_32F,Y,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}

void trial(cublasHandle_t h, const uint16_t* w, int n, int unique, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> host(n*stride,0x3c);
    std::vector<int> order(n);
    std::iota(order.begin(),order.end(),0);
    std::shuffle(order.begin(),order.end(),rng);
    for(int i=0;i<n;++i) {
        uint8_t* d=host.data()+order[i]*stride;
        if(i>=unique) {
            std::memcpy(d,host.data()+order[i%unique]*stride,stride);
            d[145]=(uint8_t)rng();
        } else {
            for(int c=0;c<24;++c) for(int b=0;b<8;++b) {
                uint8_t* block=d+256*c+18*b;
                unsigned v=rng();
                uint16_t scale=0x1000+(v%0x1300u);
                if((v&7)==0) scale=uint16_t(v&0x3ff);
                if((v&31)==0) scale=0;
                if(v&256) scale|=0x8000;
                std::memcpy(block,&scale,2);
                for(int j=2;j<18;++j) block[j]=(uint8_t)rng();
            }
        }
    }
    const int packed=strata::ds4::eg_unique17(host.data(),n,stride);
    assert(packed==((unique+255)&~255));
    Vec<uint8_t> src(n*stride);
    Vec<float> tmp(256*X), ref(n*Y), copy(768*Y), a(n*D*H+64), b(n*D*H+64), wk(H*D);
    Vec<uint16_t> f(n*X), g(768*X);
    Vec<unsigned> bad(3);
    const int size=n*D*H+64;
    CHECK(cudaMemcpy(src.p,host.data(),host.size(),cudaMemcpyHostToDevice));
    CHECK(cudaMemset(bad.p,255,12));
    seed_f32<<<1024,256>>>(wk.p,H*D,seed+21);
    seed_f32<<<1024,256>>>(a.p,size,seed+5);
    CHECK(cudaMemcpy(b.p,a.p,size*4,cudaMemcpyDeviceToDevice));
    for(int i=0;i<n;i+=256) {
        engram_dequant_tok_kernel<<<256*24,256>>>(src.p+i*stride,stride,24,256,tmp.p,2);
        rows_f16_kernel<<<dim3(24,256),256>>>(tmp.p,X,nullptr,X,f.p+i*X);
    }
    for(int i=0;i<n;i+=768) {
        int count=std::min(n-i,768);
        project(h,w,f.p+i*X,ref.p+i*Y,count);
        engram_gate_kernel<<<dim3(H,count),1024>>>(a.p+32+i*D*H,ref.p+i*Y,wk.p,H,D,1e-6f);
    }
    for(int i=0;i<packed;i+=768) {
        int count=std::min(packed-i,768);
        eg_input17_kernel<<<dim3(24,count),256>>>(src.p,i,g.p);
        compare<uint16_t><<<dim3(24,count),256>>>(f.p,g.p,X,i,count,src.p,bad.p,true);
        project(h,w,g.p,copy.p,count);
        compare<unsigned><<<dim3(100,n),256>>>((unsigned*)ref.p,(unsigned*)copy.p,Y,i,count,src.p,bad.p+1,false);
        eg_gate17_kernel<<<dim3(H,n),1024>>>(b.p+32,copy.p,wk.p,H,D,1e-6f,src.p,i,count);
    }
    compare<unsigned><<<dim3(1024,1),256>>>((unsigned*)a.p,(unsigned*)b.p,size,0,1,nullptr,bad.p+2,false);
    CHECK(cudaGetLastError());
    unsigned state[3]{};
    CHECK(cudaMemcpy(state,bad.p,sizeof(state),cudaMemcpyDeviceToHost));
    printf("rows=%d unique=%d projected=%d input=%x kv=%x hidden=%x\n",n,unique,packed,state[0],state[1],state[2]);
    for(unsigned x:state) if(x!=~0u) exit(3);
}
int main(int argc,char** argv) {
    const int id=argc>1?std::atoi(argv[1]):0;
    CHECK(cudaSetDevice(id));
    cudaDeviceProp p;
    CHECK(cudaGetDeviceProperties(&p,id));
    printf("gpu=%d arch=%s\n",id,p.gcnArchName);
    auto begin=std::chrono::steady_clock::now();
    cublasHandle_t h{};
    CHECK(cublasCreate(&h));
    Vec<uint16_t> w(X*Y);
    seed_tile<<<2048,256>>>(w.p);
    const int plan[][2]={{512,1},{768,256},{768,257},{1024,765},{3072,931},{4096,2150}};
    for(auto& c:plan) trial(h,w.p,c[0],c[1],c[0]+37*c[1]+601*id);
    CHECK(cublasDestroy(h));
    printf("exact 6 cases elapsed=%.3fs\n",std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count());
}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", required=True, type=Path)
    with parser.parse_args().emit.open("x", encoding="utf-8", newline="\n") as out:
        out.write(emit())
