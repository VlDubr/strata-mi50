"""Run with CXX=g++ or CXX=clang++ python3 tools/test_mi50_fat17_dispatch.py.

Exercise the real dispatch header and both model call sites on the CPU. The
BLAS doubles check the product contract, without performing matrix arithmetic.
"""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"
FLAGS = ("STRATA_ROCBLAS_AVAILABLE", "STRATA_USE_HIP", "STRATA_EXPERIMENTAL_GFX906")

STUB_TEST = r"""
#include "ds4_fat17.hpp"
#include <cassert>
int main() {
    strata::ds4::Fat17Gemm g;
    int stream;
    g.prepare(3, &stream, 5120, 2304, "3");
    assert(!g.run(&stream, 5120, 65, 2304, nullptr, nullptr, nullptr));
    assert(!g.query(&stream,32768,0,6528,768,1280,1280,32768,0.f,nullptr,nullptr,nullptr));
    g.report(3);
    g.release();
}
"""

ROCBLAS = r"""
#pragma once
#include <cassert>
#include <string>
#include <algorithm>
#include <climits>
using hipStream_t = int*;
using cudaStream_t = hipStream_t;
struct hipDeviceProp_t { char gcnArchName[128]; };
struct Handle { hipStream_t stream; };
using rocblas_handle = Handle*;
enum { hipSuccess, rocblas_operation_transpose, rocblas_operation_none,
       rocblas_datatype_f16_r, rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index,
       rocblas_status_success = 0 };
constexpr int D = 5120, FF = 2304;
constexpr const char* build = "5.6.0.8d1ae90eff7";
int stream1, stream2;
enum Failure { none, props, version, create, null_handle, bind, gemm };
struct Mock {
    const char* arch = "gfx906:sramecc+:xnack-";
    const char* library = build;
    Failure fail = none;
    Handle handle{};
    bool live = false, fallback_error = false, tiled = false;
    int probes = 0, versions = 0, creates = 0, binds = 0, destroys = 0;
    int launches = 0, fallbacks = 0;
} mock;

int hipGetDeviceProperties(hipDeviceProp_t* p, int device) {
    assert(device == 3);
    ++mock.probes;
    std::strcpy(p->gcnArchName, mock.arch);
    return mock.fail == props;
}
int rocblas_get_version_string(char* v, size_t cap) {
    ++mock.versions;
    assert(cap > std::strlen(mock.library));
    std::strcpy(v, mock.library);
    return mock.fail == version;
}
int rocblas_create_handle(rocblas_handle* h) {
    assert(!mock.live);
    ++mock.creates;
    if (mock.fail == create) return 1;
    if (mock.fail == null_handle) { *h = nullptr; return 0; }
    mock.live = true;
    *h = &mock.handle;
    return 0;
}
int rocblas_set_stream(rocblas_handle h, hipStream_t s) {
    assert(mock.live && h == &mock.handle && s == &stream1);
    ++mock.binds;
    h->stream = s;
    return mock.fail == bind;
}
int rocblas_destroy_handle(rocblas_handle h) {
    assert(h == &mock.handle && mock.live);
    ++mock.destroys;
    mock.live = false;
    return 0;
}
struct Product {
    int m, n, k, id;
    const void *w, *x;
    void* y;
} want;
void product(int m, int n, int k, const float* alpha, const void* a, int lda,
             const void* b, int ldb, const float* beta, void* c, int ldc) {
    assert(m == want.m && n == want.n && k == want.k);
    assert(*alpha == 1.f && *beta == 0.f);
    assert(a == want.w && b == want.x && c == want.y);
    assert(lda == k && ldb == k && ldc == (m == 6528 ? 32768 : k == 6144 ? 25600 : m));
}
int rocblas_gemm_ex(rocblas_handle h, int ta, int tb, int m, int n, int k,
                    const float* alpha, const void* a, int at, int lda,
                    const void* b, int bt, int ldb, const float* beta, void* c, int ct,
                    int ldc, void* d, int dt, int ldd, int compute, int algo, int id, unsigned flags) {
    assert(mock.live && h == &mock.handle && h->stream == &stream1);
    assert(ta == rocblas_operation_transpose && tb == rocblas_operation_none);
    assert(at == rocblas_datatype_f16_r && bt == at);
    assert(ct == rocblas_datatype_f32_r && dt == ct && compute == ct);
    assert(c == d && ldd == ldc);
    assert(algo == rocblas_gemm_algo_solution_index && id == want.id && flags == 0);
    if (k == 6144 || m == 6528) {
        assert(want.id && want.m == m && want.n == n && want.k == k);
        assert(a == want.w && b == want.x && *alpha == 1 && *beta == 0 && lda == k && ldb == k);
        assert(ldc == (m == 6528 ? 32768 : 25600));
        assert(c == static_cast<float*>(want.y) + (mock.tiled ? mock.launches*m : 0));
    } else product(m,n,k,alpha,a,lda,b,ldb,beta,c,ldc);
    ++mock.launches;
    return mock.fail == gemm;
}
"""

CALLERS = r"""
#include "ds4_fat17.hpp"
using strata::ds4::Fat17Gemm;
enum { CUBLAS_STATUS_SUCCESS, CUBLAS_OP_T, CUBLAS_OP_N, CUDA_R_16F, CUDA_R_32F,
       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP };
int cublasGemmEx(int blas, int ta, int tb, int m, int n, int k, const float* alpha,
                 const void* a, int at, int lda, const void* b, int bt, int ldb,
                 const float* beta, void* c, int ct, int ldc, int compute, int algo) {
    assert(blas == 37 && ta == CUBLAS_OP_T && tb == CUBLAS_OP_N);
    assert(at == CUDA_R_16F && bt == at && ct == CUDA_R_32F);
    assert(compute == CUBLAS_COMPUTE_32F && algo == CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    product(m,n,k,alpha,a,lda,b,ldb,beta,c,ldc);
    ++mock.fallbacks;
    return mock.fallback_error;
}
namespace x3 {
struct Layout { int trellis[3]{}; };
struct SetArgs { Layout lay; float limit = 0; };
}
namespace gg {
int expert_type(const x3::Layout&, int) { return 0; }
namespace iq {
bool f16_rows(int, const uint8_t*, int, int, uint16_t*, int, cudaStream_t) { return true; }
bool fused = false;
int gathers = 0;
const int* last = nullptr;
bool f16_rows(int, const uint8_t*, const uint8_t*, int, int, uint16_t*, const uint16_t*, const int*, int n,
              uint16_t*, bool& ready, cudaStream_t) {
    if (fused) assert(n == 24);
    ready = fused;
    return true;
}
void gather_f16(const uint16_t*, int, const int* idx, int, int, uint16_t*, cudaStream_t) { ++gathers; last = idx; }
void swiglu_f16(const float*, int, int, int, float, uint16_t*, int, cudaStream_t) {}
}
}
struct Chunk {
    Fat17Gemm fat17;
    int blas = 37, fat_r = 24, row_tok[1026]{};
    alignas(16) uint16_t fat_w[2*FF*D], fat_x[1024*D], x16[1026*D], h16[1026*FF];
    alignas(16) float fat_gu[1024*2*FF], y[1026*D];
};
static Chunk c;
"""

DENSE = r"""
#include "ds4_fat17.hpp"
using strata::ds4::Fat17Gemm;
enum { CUBLAS_STATUS_SUCCESS, CUBLAS_OP_T, CUBLAS_OP_N, CUDA_R_16F, CUDA_R_32F,
       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP };
using cublasStatus_t = int;
namespace strata::ds4 { bool dense_pfgemm_default(int,bool) { return false; } }
int env_tri(const char*) { return 0; }
bool defaults_026() { return false; }
bool strata_pf_gemm_f16_ld(...) { assert(false); return false; }

struct Dev { hipStream_t st = &stream1; };
struct Chunk {
    Fat17Gemm fat17;
    int blas = 37, A = 768, C = 3072;
    alignas(16) uint16_t qbuf[3072*1280];
    uint16_t* qr16 = qbuf;
    alignas(16) float q[32768];
    size_t w16_elems = 8u<<20;
    alignas(16) uint16_t w16[8<<20], x16[16];
    alignas(16) float o[768*32768], qr[16], kvr[16], compressor[16];
};
static Chunk c;
static Dev dev;
static auto* x = reinterpret_cast<uint16_t*>(c.o);
static float* y = c.o + 768*6144/2;
int reconstructed, groups, fused;
int slab_rows, tails, qfallback;
bool reject, reject_tail;
namespace x3 {
struct Mat { int n,k,fmt=1; };
Mat view(Mat m,int off,int n) {
    if (m.n==32768) {
        assert(off==reconstructed*6528 && n==(off==32640 ? 128 : 6528));
    } else assert(m.n==25600 && off==reconstructed*1280 && n==1280);
    return {n,m.k,m.fmt};
}
void reconstruct_rows(Mat,uint16_t*,bool,hipStream_t) { assert(false); }
}
namespace gg {
using x3::view;
void rows(x3::Mat m,uint16_t* w,bool,hipStream_t st) {
    assert(w==c.w16 && st==dev.st && (m.n==1280 || m.n==512 || m.n==6528 || m.n==128)); ++reconstructed;
}
}
int cublasGemmEx(int blas, int ta, int tb, int m, int n, int k, const float* alpha,
                 const void* a, int at, int lda, const void* b, int bt, int ldb,
                 const float* beta, void* dst, int ct, int ldc, int compute, int algo) {
    assert(blas==37 && ta==CUBLAS_OP_T && tb==CUBLAS_OP_N && at==CUDA_R_16F && bt==at && ct==CUDA_R_32F);
    assert(compute==CUBLAS_COMPUTE_32F && algo==CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if(k==1280) {
        assert(ldc==32768 && lda==k && ldb==k && n==want.n && b==want.x && a==c.w16);
        assert(m==(reconstructed==6 ? 128 : 6528) && dst==c.q+(reconstructed-1)*6528);
        ++qfallback;
        return 0;
    }
    if(k==5120) {
        product(m,n,k,alpha,a,lda,b,ldb,beta,dst,ldc);
        ++mock.fallbacks;
        return mock.fallback_error;
    }
    assert(m==1280 && k==6144 && lda==k && ldb==k && ldc==25600 && *alpha==1 && *beta==0);
    int r=int((static_cast<const uint16_t*>(b)-x)/6144);
    assert(a==c.w16 && b==x+r*k && dst==y+r*ldc+(reconstructed-1)*1280);
    if (n>256) {
        assert(!r && n==((slab_rows==675 || slab_rows==673) ? 512 : slab_rows));
        ++fused;
        return reject;
    }
    assert(n==std::min(slab_rows-r,256) && r%256==0 && r<slab_rows);
    if (r==512 && n<256 && fused && !groups && !reject) { ++tails; return reject_tail; }
    ++groups;
    return mock.fallback_error;
}

struct Engine {
@GEMM@
} engine;
int main() {
    std::string err;
    auto& g=c.fat17;
    auto setup=[&](const char* q) {
        g.release(); g=Fat17Gemm{}; mock=Mock{};
        g.prepare(3,&stream1,D,FF,*q == '3' ? "3" : "1",q);
    };
    auto project=[&](int n,int f,int old) {
        slab_rows=n;
        reconstructed=groups=fused=tails=0;
        want={1280,n,6144,-605559679,c.w16,x,y};
        assert(engine.gemm(dev,c,{25600,6144},x,6144,n,y,25600,0.f,err,256));
        assert(reconstructed==20 && groups==old && fused==f);
    };
    project(768,0,60);  // first layer before lazy FAT17 initialization
    setup("1");
    project(768,0,60);
    setup("2");
    auto ok=[&](int off=0,int width=1280,int rows=768,int k=6144,int group=256,
                int ldx=6144,int ldy=25600,float beta=0.f) {
        return g.fuse_engram(&stream1,25600,off,width,rows,k,group,ldx,ldy,beta,c.w16,x,y,c.o);
    };
    for(int i=0;i<20;++i) assert(ok(1280*i));
    for(int off:{INT_MIN,-1280,1,128,25599,25600,INT_MAX}) assert(!ok(off));
    assert(!ok(0,1152) && !ok(0,1408) && !ok(0,1280,767) && !ok(0,1280,769));
    assert(!ok(0,1280,768,6143) && !ok(0,1280,768,6144,0));
    assert(!ok(0,1280,768,6144,256,6145) && !ok(0,1280,768,6144,256,6144,25599));
    assert(!ok(0,1280,768,6144,256,6144,25600,1));
    auto ptr=[&](hipStream_t st,int full,const uint16_t* w,const uint16_t* in,float* out) {
        return g.fuse_engram(st,full,0,1280,768,6144,256,6144,25600,0.f,w,in,out,c.o);
    };
    assert(!ptr(&stream2,25600,c.w16,x,y) && !ptr(&stream1,25599,c.w16,x,y));
    assert(!ptr(&stream1,25600,c.w16+1,x,y) && !ptr(&stream1,25600,c.w16,x+8,y));
    assert(!ptr(&stream1,25600,c.w16,x,y+4) && !ptr(&stream1,25600,nullptr,x,y));
    project(256,0,20);
    project(512,0,40);
    project(768,20,0);
    reject=true;
    project(768,1,60);
    project(768,0,60);
    assert(g.engram==20 && g.engram_refused==1 && g.enabled);
    mock.fallback_error=true;
    reconstructed=0;
    assert(!engine.gemm(dev,c,{25600,6144},x,6144,768,y,25600,0.f,err,256));
    assert(reconstructed==1 && !err.empty());
    mock.fallback_error=false;
    auto latent=[&](int m,int n,float* dst) {
        want={m,n,5120,m==1280?-605559663:-605559679,c.w16,c.x16,dst};
        return engine.gemm(dev,c,{m,5120},c.x16,5120,n,dst,m,0.f,err);
    };
    assert(latent(1280,3049,c.qr) && latent(512,3049,c.kvr) && latent(512,3072,c.compressor));
    assert(mock.fallbacks==3 && !mock.launches);
    assert(latent(1280,3072,c.qr) && latent(512,3072,c.kvr));
    assert(mock.launches==2 && g.wqa==1 && g.wkv==1);
    mock.fail=gemm;
    assert(latent(512,3072,c.kvr) && !g.enabled && g.refused==1);
    assert(latent(1280,3072,c.qr) && mock.launches==3 && mock.fallbacks==5);
    g.report(3);
    setup("1");
    assert(latent(1280,3072,c.qr) && latent(512,3072,c.kvr) && mock.fallbacks==2 && !mock.launches);
    reject=false;
    setup("3");
    mock.tiled=true;
    project(768,20,0);
    project(256,0,0);
    assert(mock.launches==20 && g.engram==20 && g.eg_tail==20);
    project(512,20,0);
    for (int n : {745,743,731,710,741,706}) project(n,20,0);
    for (int n : {673,675}) { project(n,20,0); assert(tails==20); }
    for (int n : {257,511,513,672,674,676,709,711,740,742,744,746,767}) project(n,0,20*((n+255)/256));
    assert(g.eg_tail==200 && !g.engram_refused);
    reject_tail=true;
    project(675,1,60);
    assert(tails==1 && g.engram_refused==1);
    project(512,0,40);
    reject_tail=false;
    setup("3");
    mock.tiled=true;
    mock.fail=gemm;
    project(256,0,20);
    assert(!g.enabled && g.refused==1 && g.engram_refused==1 && !g.eg_tail);
    setup("3");
    auto fourth=[&](int n,int start,int accelerated) {
        reconstructed=qfallback=mock.launches=0;
        mock.tiled=true;
        want={6528,n,1280,-605559663,c.w16,c.qr16+start*1280,c.q};
        assert(engine.gemm(dev,c,{32768,1280},c.qr16+start*1280,1280,n,c.q,32768,0.f,err));
        assert(reconstructed==6 && mock.launches==accelerated && qfallback==6-(mock.fail==gemm ? 0 : accelerated));
    };
    for(int n:{745,710,743,741,675,673,731,706}) {
        fourth(n,2304,5);
        fourth(n,0,0);
        assert(latent(1280,2304+n,c.qr) && latent(512,2304+n,c.kvr));
    }
    assert(g.filtered && g.query_tail==40 && g.wqa_tail==8 && g.wkv_tail==8);
    c.A=767;
    fourth(745,2304,0);
    c.A=768;
    c.C=3048;
    fourth(745,2304,0);
    c.C=3072;
    assert(!g.queries && !g.wqa && !g.wkv);
    for(int n:{672,674,676,705,707,709,711,730,732,740,742,744,746,767}) {
        fourth(n,2304,0);
        assert(latent(1280,2304+n,c.qr) && latent(512,2304+n,c.kvr) && !mock.launches);
    }
    assert(latent(512,3049,c.compressor) && !mock.launches);
    assert(!g.latent(dev.st,512,0,512,INT_MIN,5120,5120,512,0.f,c.w16,c.x16,c.kvr));
    g.report(3);
    mock.fail=gemm;
    fourth(745,2304,1);
    assert(!g.enabled && g.refused==1 && qfallback==6);
    setup("2");
    fourth(745,2304,0);
    assert(!g.dense3);
    g.release();
    assert(!g.dense2);
}
"""


TEST = r"""
void prepare(Fat17Gemm& g) { g.prepare(3, &stream1, D, FF, "1"); }

void reject_setup(const char* mode) {
    Fat17Gemm g;
    g.prepare(3, &stream1, D, FF, mode);
    assert(!mock.live && !g.enabled && !g.handle);
    assert(!g.run(&stream1, D, 65, FF, c.fat_w, c.h16, c.y));
    g.report(3);
    g.release();
    assert(mock.launches == 0);
}

void setup_tests(const char* mode) {
    mock = Mock{};
    Fat17Gemm g;
    g.prepare(3, &stream1, D, FF, nullptr);
    for (auto bad : {"", "0", "true", "01", "1 ", "11", "02", "2 ", "20",
                     "03", "+3", " 3", "3 ", "3\n", "3x", "30", "04", "4 ", "40", "5x", "05", "6"})
        g.prepare(3, &stream1, D, FF, bad);
    g.prepare(3, &stream1, D+1, FF, mode);
    g.prepare(3, &stream1, D, FF-1, mode);
    assert(!g.enabled && !mock.probes && !mock.creates);
    for (auto arch : {"", "gfx90", "gfx9060", "gfx906+", "gfx908", "gfx1100"}) {
        mock = Mock{};
        mock.arch = arch;
        reject_setup(mode);
        assert(mock.probes == 1 && !mock.versions && !mock.creates);
    }
    for (auto lib : {"", "5.6.0", "5.6.0.8d1ae90eff", "5.6.0.8d1ae90eff8", "5.6.0.8d1ae90eff7+"}) {
        mock = Mock{};
        mock.library = lib;
        reject_setup(mode);
        assert(mock.versions == 1 && !mock.creates);
    }
    for (auto fail : {props, version, create, null_handle, bind}) {
        mock = Mock{};
        mock.fail = fail;
        reject_setup(mode);
        assert(mock.creates == (fail == create || fail == null_handle || fail == bind));
        assert(mock.binds == (fail == bind) && mock.destroys == (fail == bind));
    }
}

void dense_query(const char* mode) {
    mock = Mock{};
    mock.arch = "gfx906";
    Fat17Gemm g;
    auto query = [&](int off, int m=6528, int n=768, int k=1280, int ldx=1280, int ldy=32768, float beta=0.f) {
        return g.query(&stream1,32768,off,m,n,k,ldx,ldy,beta,c.fat_w,c.fat_x,c.y);
    };
    for (auto v : {"", "0", "11", " 1", "02", "2 ", "03", " 3", "3 ", "30", "4"}) {
        g.prepare(3,&stream1,D,FF,mode,v);
        assert(!query(0));
        g.release();
    }
    g.prepare(3,&stream1,D,FF,mode, *mode == '1' ? "1" : "2");
    want = {6528,768,1280,-605559663,c.fat_w,c.fat_x,c.y};
    for (int off : {-6528, 1, 128, 32640, INT_MIN, INT_MAX}) assert(!query(off));
    assert(!query(32640,128));
    assert(!query(0,6528,767));
    assert(!query(0,6528,768,1279));
    assert(!query(0,6528,768,1280,1281));
    assert(!query(0,6528,768,1280,1280,6528));
    assert(!query(0,6528,768,1280,1280,32768,1.f));
    assert(!g.query(&stream2,32768,0,6528,768,1280,1280,32768,0.f,c.fat_w,c.fat_x,c.y));
    assert(!g.query(&stream1,32768,0,6528,768,1280,1280,32768,0.f,c.fat_w,c.fat_x,c.y+1));
    assert(!mock.launches);
    for (int i=0; i<5; ++i) assert(query(i*6528));
    assert(g.queries == 5 && !g.gate && !g.down);
    mock.fail = gemm;
    assert(!query(0) && !g.enabled && g.refused == 1);
    assert(!query(0) && mock.launches == 6);
    g.release();
    assert(!g.dense && !query(0));
}
void rows(const char* mode) {
    const bool extra = *mode == '2', filtered = *mode >= '3';
    const bool small = *mode >= '4', wide = *mode == '5';
    mock = Mock{};
    mock.arch = "gfx906";
    Fat17Gemm g;
    g.prepare(3, &stream1, D, FF, mode);
    g.prepare(3, &stream2, D, FF, filtered ? "1" : "3");
    assert(!g.dense && g.extended == extra && g.filtered == filtered);
    assert(mock.creates == 1 && mock.binds == 1 && mock.probes == 1);
    auto check = [&](int m, int n, int k, int id) {
        want = {m,n,k,id,c.fat_w,c.fat_x,c.fat_gu};
        const int before = mock.launches;
        assert(g.run(&stream1,m,n,k,c.fat_w,c.fat_x,c.fat_gu) == (id != 0));
        assert(mock.launches == before + (id != 0));
    };
    for (int n = -1; n <= 2048; ++n) {
        const bool keep = (32<n && n<49) || (64<n && n<129) || (192<n && n<385);
        check(D,n,FF, (filtered ? keep : n >= 24 && n <= 481) ? -605559675 : 0);
        const bool regular = !filtered && n >= 24 && n <= (extra ? 64 : 48);
        const bool large = wide && 481 < n && n < 1024 && !(512 < n && n <= 576) && !(640 < n && n <= 672);
        check(2*FF,n,D, regular || (small && n > 76 && n < 96) ? -605559662 :
                         large && 704 < n && n < 769 ? -605559682 : large || n == 1024 ? -605559681 : 0);
        if (small) { check(2*FF-1,n,D,0); check(2*FF,n,D+1,0); }
    }
    for (int n : {INT_MIN, INT_MAX}) { check(D,n,FF,0); check(2*FF,n,D,0); }
    check(D+1,24,FF,0);
    check(D,24,FF+1,0);
    check(2*FF-1,24,D,0);
    check(2*FF,24,D-1,0);
    check(2*FF-1,49,D,0);
    check(2*FF,64,D+1,0);
    check(D+1,65,FF,0);
    check(D,65,FF+1,0);
    check(2*FF-1,1024,D,0);
    check(2*FF,1024,D-1,0);
    assert(g.gate == (wide ? 466u : small ? 20u : filtered ? 1u : extra ? 42u : 26u) && g.down == (filtered ? 272u : 458u) && !g.refused);
    assert(!g.run(&stream2,2*FF,49,D,c.fat_w,c.fat_x,c.fat_gu));
    assert(!g.run(&stream1,2*FF,64,D,c.fat_w,c.fat_x+1,c.fat_gu));
    const int before = mock.launches;
    assert(!g.run(&stream2,D,65,FF,c.fat_w,c.h16,c.y));
    assert(!g.run(&stream2,2*FF,1024,D,c.fat_w,c.fat_x,c.fat_gu));
    assert(!g.run(&stream1,2*FF,1024,D,c.fat_w,c.fat_x+1,c.fat_gu));
    assert(!g.run(&stream1,D,65,FF,nullptr,c.h16,c.y));
    assert(!g.run(&stream1,D,65,FF,c.fat_w,nullptr,c.y));
    assert(!g.run(&stream1,D,65,FF,c.fat_w,c.h16,nullptr));
    for (int i=1; i<8; ++i) {
        assert(!g.run(&stream1,D,65,FF,c.fat_w+i,c.h16,c.y));
        assert(!g.run(&stream1,D,65,FF,c.fat_w,c.h16+i,c.y));
        if (i < 4) assert(!g.run(&stream1,D,65,FF,c.fat_w,c.h16,c.y+i));
    }
    for (int n : {77,95,482,577,673,705,768,1023}) {
        assert(!g.run(&stream2,2*FF,n,D,c.fat_w,c.fat_x,c.fat_gu));
        assert(!g.run(&stream1,2*FF,n,D,c.fat_w,c.fat_x+1,c.fat_gu));
    }
    assert(mock.launches == before && g.enabled && !g.refused);
    check(D,65,FF,-605559675);
    g.report(3);
    g.release();
    g.release();
    g.report(3);
    check(D,65,FF,0);
    assert(mock.destroys == 1 && !mock.live && !g.extended && !g.filtered && !g.gu_small && !g.gu_wide);
    prepare(g);
    check(D,24,FF,-605559675);
    check(2*FF,49,D,0);
    g.release();
}

void gu_fail(const char* mode, int n, int id) {
    mock = Mock{};
    c.fat17 = Fat17Gemm{};
    c.fat17.prepare(3,&stream1,D,FF,mode);
    c.fat_r = 1024;
    want = {2*FF,n,D,id,c.fat_w,c.fat_x,c.fat_gu};
    mock.fail = gemm;
    std::string err;
    uint8_t blob{};
    assert(fat_gate_up(c, {}, &blob, 2, n, 1, D, FF, &stream1, err));
    assert(!c.fat17.enabled && c.fat17.refused == 1 && mock.launches == 1 && mock.fallbacks == 1);
    c.fat17.release();
}

void callers(bool gate, bool filtered) {
    mock = Mock{};
    c.fat17 = Fat17Gemm{};
    c.fat17.prepare(3,&stream1,D,FF,filtered ? "3" : "1");
    c.fat_r = filtered ? 1024 : 24;
    std::string err;
    uint8_t blob{};
    auto run = [&](int n) {
        if (gate) {
            want = {2*FF,std::min(n,c.fat_r),D,filtered ? -605559681 : -605559662,c.fat_w,c.fat_x,c.fat_gu};
            return fat_gate_up(c, {}, &blob, 2, n, 1, D, FF, &stream1, err);
        }
        want = {D,n,FF,-605559675,c.fat_w,c.h16+FF,c.y+D};
        return fat_down(c, {}, &blob, 1, n, D, FF, &stream1, err);
    };
    const int eligible = filtered ? (gate ? 1024 : 65) : 24;
    assert(run(filtered ? (gate ? 48 : 129) : 23) && !mock.launches && mock.fallbacks == 1);
    const int count = gate && !filtered ? 2 : 1;
    gg::iq::gathers = 0;
    gg::iq::fused = gate && !filtered;
    assert(run(filtered ? eligible : 48) && mock.launches == count && mock.fallbacks == 1);
    assert(gg::iq::gathers == int(gate));
    if (gate) assert(gg::iq::last == c.row_tok + 2 + (filtered ? 0 : 24));
    gg::iq::fused = false;
    mock.fail = gemm;
    assert(run(eligible) && mock.launches == count+1 && mock.fallbacks == 2);
    assert(!c.fat17.enabled && c.fat17.refused == 1);
    mock.fail = none;
    prepare(c.fat17);
    assert(run(eligible) && mock.launches == count+1 && mock.fallbacks == 3);
    mock.fallback_error = true;
    assert(!run(eligible) && mock.fallbacks == 4 && !err.empty());
    c.fat17.report(3);
    c.fat17.release();
    assert(mock.destroys == 1 && !mock.live);
}
int main() {
    for (auto mode : {"1", "2", "3", "4", "5"}) {
        setup_tests(mode);
        dense_query(mode);
        rows(mode);
    }
    gu_fail("4",77,-605559662);
    gu_fail("5",577,-605559681);
    gu_fail("5",705,-605559682);
    for (bool filtered : {false,true}) {
        callers(true,filtered);
        callers(false,filtered);
    }
}
"""


class Fat17Dispatch(unittest.TestCase):
    def compile_run(self, source, header, flags):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "rocblas").mkdir()
            (root / "rocblas/rocblas.h").write_text(header)
            cpp = root / "test.cpp"
            cpp.write_text(source)
            exe = root / "test"
            subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O1",
                            "-Wall", "-Wextra", "-Werror", "-fsanitize=undefined",
                            "-fno-sanitize-recover=all", "-I", root, "-I", SRC,
                            *(f"-D{flag}=1" for flag in flags), cpp, "-o", exe], check=True)
            result = subprocess.run([exe], capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
            return result.stderr

    def test_dense_tiles(self):
        model = (SRC / "ds4_model.cu").read_text(encoding="utf-8")
        start = model.index("    bool gemm(Dev& d, Chunk& c,")
        code = model[start:model.index("    // ---- the busy experts", start)]
        stderr = self.compile_run(DENSE.replace("@GEMM@", code), ROCBLAS, FLAGS)
        self.assertEqual(stderr.splitlines(), [
            "ds4 dense17 gpu=3 engram_tiles=20 engram_refused=1 wqa=1 wkv=1",
            "ds4 dense17 gpu=3 query=0",
            "ds4 fat_blas17 gpu=3 gate=0 down=0 refused=1",
            "ds4 dense_ext17 gpu=3 query_tail=40 eg_tail=0 wqa_tail=8 wkv_tail=8",
            "ds4 dense17 gpu=3 engram_tiles=0 engram_refused=0 wqa=0 wkv=0",
            "ds4 dense17 gpu=3 query=0",
            "ds4 fat_blas17 gpu=3 gate=0 down=0 refused=0",
        ])

    def test_stub(self):
        for absent in FLAGS:
            with self.subTest(absent=absent):
                flags = [f for f in FLAGS if f != absent]
                self.assertEqual(self.compile_run(STUB_TEST, "#error Unexpected rocBLAS include", flags), "")

    def test_dispatch_and_fallback(self):
        model = (SRC / "ds4_model.cu").read_text(encoding="utf-8")
        # Compile the actual methods so the test observes short-circuiting,
        # offsets, chunk splitting and fallback failures at the caller.
        methods = []
        for name in ("fat_gate_up", "fat_down"):
            start = model.index(f"    bool {name}(")
            end = model.index("\n    }", start) + len("\n    }")
            methods.append(model[start:end])
        stderr = self.compile_run(CALLERS + "\n".join(methods) + TEST, ROCBLAS, FLAGS)
        self.assertEqual(stderr.splitlines(), [
            "ds4 fat_blas17 gpu=3 gate=26 down=459 refused=0",
            "ds4 fat_blas17 gpu=3 gate=42 down=459 refused=0",
            "ds4 fat_blas17 gpu=3 gate=1 down=273 refused=0",
            "ds4 fat_blas17 gpu=3 gate=20 down=273 refused=0",
            "ds4 fat_blas17 gpu=3 gate=466 down=273 refused=0",
            "ds4 fat_blas17 gpu=3 gate=2 down=0 refused=1",
            "ds4 fat_blas17 gpu=3 gate=0 down=1 refused=1",
            "ds4 fat_blas17 gpu=3 gate=1 down=0 refused=1",
            "ds4 fat_blas17 gpu=3 gate=0 down=1 refused=1",
        ])


if __name__ == "__main__":
    unittest.main()
