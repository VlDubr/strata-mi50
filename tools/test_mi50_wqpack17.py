#!/usr/bin/env python3
"""CPU oracle for lossless MI50 Q5_K WQ_B packing and dispatch.

CXX=g++ UBSAN=1 python3 -B tools/test_mi50_wqpack17.py
CXX=clang++ UBSAN=1 python3 -B tools/test_mi50_wqpack17.py

Replay production LDS staging and stores in two serial passes. The host checks
every bit in the layout, all decoded weights and launch selection. It cannot
model HIP synchronization, wave instructions, or device floating-point modes.
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ENGINE = Path(__file__).resolve().parents[1] / "engine"
SRC = ENGINE / "src/dsv41_mi50"
CXX = os.environ.get("CXX", "c++")


def source():
    def read(name):
        return (SRC / name).read_text(encoding="utf-8")

    def get(text, begin, end="\n}"):
        i = text.index(begin)
        return text[i:text.index(end, i) + len(end)]

    def struct(text, name):
        return get(text, "struct " + name + " {", "\n};")

    ex = read(ENGINE / "include/strata/dsv41/exl3.hpp")
    gg, gh = read("ds4_gguf.cu"), read("ds4_gguf.cuh")
    iq, ih = read("ds4_iq.cu"), read("ds4_iq.cuh")
    gem = read("ds4_gemv12.inc")
    layout = read("ds4_wqpack17.inc")
    model = read("ds4_model.cu")
    guard = get(model[model.index('bool ok = mat(d, A + "wq_a"'):], "if (pk.gguf && nm == 1 && !l.mtp && l.ahn == 64", "\n            }")
    low_bit = get(gg, "bool low_bit = m.fmt == kFmtGG;", "#endif")
    # Phase 0 stages all lanes. Phase 1 must not reload overwritten rows.
    loop = "for (int i = threadIdx.x; i < 440;"
    assert layout.count(loop) == 1 and layout.count("__syncthreads();") == 2
    layout = layout.replace(loop, "if (!phase) " + loop)
    return "\n".join([
        PRE,
        "namespace x3 {", struct(ex, "Mat"), struct(ex, "MvJob"), "}",
        "namespace iq {",
        get(ih, "constexpr int kQ5_K =", ";"),
        get(ih, "constexpr int kTQK6 =", "constexpr bool is_tq(int type) { return tq_kbits(type) > 0; }"),
        get(ih, "constexpr int kPackedWq17 =", ";"),
        struct(ih, "MvJob"), struct(iq, "Sub"),
        get(iq, "constexpr int kMaxJobs =", ";"), struct(iq, "Jobs"),
        "namespace mi50_gemv {", get(gem, "inline bool enabled(int nc)"),
        get(gem, "__device__ __forceinline__ float q5_dot("), "}",
        "namespace mi50_sub8 {", get(read("ds4_sub8_hip.inc"), "inline int mode()"), "}",
        MOCK, layout,
        get(iq, "bool prepare_wq17("), get(iq, "bool rows_wq17("),
        get(iq, "bool mv(const MvJob* jobs, int n, cudaStream_t s)"),
        "}",
        get(gh, "constexpr int kFmtBF16 =", ";"), get(gh, "constexpr int kFmtGG =", ";"),
        get(gh, "constexpr int kFmtWq17 =", ";"), get(gh, "constexpr int kFmtQ8v17r =", ";"),
        "size_t row_stride(const x3::Mat& m) { assert(m.ld == 880); return m.ld; }",
        get(gg, "x3::Mat view("), get(gg, "static void iq_job("), get(gg, "bool pack_wq17("),
        QOPT, get(gg, "bool try_qopt17("),
        "bool low_path(const x3::Mat& m) {", low_bit, "return low_bit; }",
        ORACLE, DISPATCH.replace("@LOAD@", guard),
    ])


PRE = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#define STRATA_USE_HIP 1
#define STRATA_EXPERIMENTAL_GFX906 1
#define __global__
#define __launch_bounds__(...)
#define __shared__ static
#define __device__
#define __forceinline__ inline
#define __syncthreads() do { if (!phase) return; } while (false)

struct alignas(16) uint4 { uint32_t x,y,z,w; };
struct int4 { int x,y,z,w; };
struct { int x; } threadIdx, blockIdx;
int phase, device, last_error, sync_error, synced;
using cudaStream_t = void*;
constexpr int cudaSuccess=0;
struct cudaDeviceProp { int warpSize; const char* gcnArchName; };
int cudaGetDevice(int* d) { *d=device; return device<0; }
int cudaGetDeviceProperties(cudaDeviceProp* p,int d) {
    p->warpSize=d==1 ? 32 : 64;
    p->gcnArchName=d==2 ? "gfx9060" : d==3 ? "gfx908" : "gfx906:sramecc+";
    return d==4;
}
int cudaGetLastError() { return last_error; }
int cudaStreamSynchronize(cudaStream_t s) { assert(!s); ++synced; return sync_error; }
uint16_t __half_as_ushort(_Float16 h) { uint16_t u; std::memcpy(&u,&h,2); return u; }
_Float16 __ushort_as_half(uint16_t u) { _Float16 h; std::memcpy(&h,&u,2); return h; }
float __half2float(_Float16 h) { return float(h); }
_Float16 __float2half_rn(float f) { return _Float16(f); }
float __fmul_rn(float x,float y) { return x*y; }
float __fadd_rn(float x,float y) { return x+y; }
float __fsub_rn(float x,float y) { return x-y; }
int __dp4a(int a,int b,int c) {
    int8_t x[4],y[4];
    std::memcpy(x,&a,4); std::memcpy(y,&b,4);
    for(int j=0;j<4;++j)c+=int(x[j])*y[j];
    return c;
}
namespace strata::ds4 {
uint16_t bf16_rn(float f) {
    uint32_t v; std::memcpy(&v,&f,4);
    return uint16_t((v+0x7fff+((v>>16)&1))>>16);
}
}
"""

MOCK = r"""
constexpr int kThreads=256;
int launches, ordinary, width, grid, threads;
bool execute;
int stream_tag;
cudaStream_t stream=&stream_tag;
namespace mi50_wqpack17 { struct Reader; }
namespace mi50_sub8 {
template<int C,int K,int NT,bool Stage,bool WQ,class R> void q5(Jobs) {
    static_assert(K==1280 && Stage && WQ && std::is_same_v<R,mi50_wqpack17::Reader>);
    static_assert((C==1 && NT==64) || (C==2 && NT==256));
    width=C;
}
}
template<int T,int C,class R> void mv_kernel(Jobs) {
    static_assert(T==kQ5_K && std::is_same_v<R,mi50_wqpack17::Reader>);
    width=C;
}
template<class F,class... Args>
void strata_ds4_launch(F kernel,int blocks,int nt,int shared,cudaStream_t s,Args... args) {
    assert(!shared);
    ++launches; grid=blocks; threads=nt;
    if constexpr (std::is_same_v<F,void(*)(Jobs)>) {
        assert(s==stream);
        kernel(args...);
    } else {
        if constexpr (std::is_same_v<F,void(*)(uint4*)>) {
            assert(!s && blocks==4096 && nt==320);
        } else {
            assert(s==stream && nt==160 && blocks>0);
        }
        if(execute) for(blockIdx.x=0;blockIdx.x<blocks;++blockIdx.x)
            for(phase=0;phase<2;++phase)
                for(threadIdx.x=0;threadIdx.x<nt;++threadIdx.x) kernel(args...);
    }
}
namespace tq { bool mv(const MvJob*,int,cudaStream_t) { assert(false); return false; } }
template<int T> void mv_nc(const Jobs&,int,int,int,cudaStream_t) { assert(T==kQ5_K); ++ordinary; }
#define DS4_IQ_SWITCH(t,F) return false;
"""

ORACLE = r"""
namespace pack = iq::mi50_wqpack17;
using Tile = pack::Tile;
static_assert(sizeof(Tile)==1408 && alignof(Tile)==16);
static_assert(offsetof(Tile,header)==0 && offsetof(Tile,high)==128 && offsetof(Tile,low)==384);
constexpr int rows=32768, cols=1280, stride=880, bytes=rows*stride;

struct Matrix {
    std::vector<uint4> buf;
    Matrix():buf(bytes/16+2) { std::memset(buf.data(),0xa5,bytes+32); }
    uint8_t* data() { return reinterpret_cast<uint8_t*>(buf.data()+1); }
    void guards() {
        for(int i=0;i<16;++i)assert(data()[i-16]==0xa5 && data()[bytes+i]==0xa5);
    }
};
x3::Mat matrix(const void* ptr) {
    x3::Mat m;
    m.fmt=kFmtGG; m.k=cols; m.n=rows; m.K=iq::kQ5_K; m.ld=stride; m.raw=ptr;
    return m;
}

// Scalar raw GGML Q5_K decoder. No use of production bit masks or pack helpers.
struct Raw {
    const uint8_t* p;
    int ib;
    int code(int j) const {
        int nibble = p[48+(ib/2)*32+j];
        return ((ib%2 ? nibble/16 : nibble%16) + 16*((p[16+j]>>ib)%2));
    }
    int scale(bool minimum) const {
        int i=ib%4, a=p[4+4*int(minimum)+i];
        if(ib<4)return a%64;
        int b=p[12+i];
        return (a/64)*16 + (minimum ? b/16 : b%16);
    }
    float half(int at) const {
        const int u=p[at]+256*p[at+1], e=(u>>10)&31, mant=u&1023;
        assert(e!=31);
        return std::ldexp((u&32768 ? -1.f : 1.f)*float(mant+(e?1024:0)),e?e-25:-24);
    }
    float weight(int j) const { return (half(0)*scale(false))*code(j)-half(2)*scale(true); }
};
uint16_t rounded(float f,bool bf) {
    if(!bf) {
        _Float16 half=static_cast<_Float16>(f);
        uint16_t u; std::memcpy(&u,&half,2); return u;
    }
    uint32_t u; std::memcpy(&u,&f,4);
    const unsigned tail=u%65536, top=u/65536;
    return uint16_t(top+(tail>32768 || (tail==32768 && (top&1))));
}

// Scatter one scalar code at a time into the documented lane layout.
// Every high-bit byte spans eight consecutive groups of four weights.
void reference_tile(const uint8_t* raw,int block,uint8_t* out) {
    std::memset(out,0,1408);
    for(int r=0;r<8;++r) {
        const auto* p=raw+r*stride+block*176;
        std::memcpy(out+16*r,p,16);
        for(int sub=0;sub<8;++sub) {
            Raw ref{p,sub};
            const int lane=8*r+sub;
            for(int j=0;j<32;++j) {
                int q=ref.code(j);
                out[128+4*lane+j%4] |= uint8_t((q/16)<<(j/4));
                out[384+16*lane+j%16] |= uint8_t((q%16)<<(4*(j/16)));
            }
        }
    }
}

void bit_basis() {
    // All 56,320 independent input bits in a group. Only the affected row
    // and tile can change. Zero and one guards catch omitted assignments.
    alignas(16) uint4 src[440]{};
    auto* p=reinterpret_cast<uint8_t*>(src);
    for(int r=0;r<8;r++) for(int b=0;b<5;b++) for(int bit=0;bit<176*8;bit++) {
        const int idx=r*stride+b*176+bit/8;
        p[idx]=uint8_t(1u<<(bit%8));
        Tile dest[5]{};
        for(int i=0;i<8;i++) pack::emit(src,dest,b*64+r*8+i);
        uint8_t ref[1408]; reference_tile(p,b,ref);
        assert(!std::memcmp(ref,&dest[b],sizeof(ref)));
        p[idx]=0;
    }
}
void verify(Matrix& raw,Matrix& packed) {
    uint32_t state=0x9e3779b9;
    for(int i=0;i<bytes;i++) {
        state^=state<<13;state^=state>>17;state^=state<<5;
        raw.data()[i]=uint8_t(state);
    }
    for(int i=0;i<bytes;i+=176) {
        // Finite half parameters with zeros, subnormals and both signs.
        raw.data()[i+1]&=0xbf;raw.data()[i+3]&=0xbf;
    }
    std::memcpy(packed.data(),raw.data(),bytes);
    auto m=matrix(packed.data());
    iq::execute=true;
    assert(pack_wq17(m) && m.fmt==kFmtWq17 && m.K==iq::kQ5_K && m.raw==packed.data());
    assert(synced==1 && iq::launches==1);
    assert(pack_wq17(m) && synced==1 && iq::launches==1);
    uint64_t scales=0,mins=0;
    uint32_t codes=0;
    for(int g=0;g<rows/8;g++) for(int b=0;b<5;b++) {
        uint8_t ref[1408]; reference_tile(raw.data()+g*stride*8,b,ref);
        assert(!std::memcmp(ref,packed.data()+(5*g+b)*1408,1408));
    }
    for(int r=0;r<rows;r++) for(int kb=0;kb<40;kb++) {
        Raw ref{raw.data()+r*stride+(kb/8)*176,kb%8};
        iq::Sub sub{};
        pack::Reader::read(packed.data(),r,kb,sub);
        assert(sub.s0==sub.s1 && sub.s0==ref.scale(false));
        assert(sub.d==ref.half(0) && sub.m0==sub.m1 && sub.m0==ref.half(2)*ref.scale(true));
        scales|=uint64_t(1)<<sub.s0;mins|=uint64_t(1)<<ref.scale(true);
        int8_t vals[32];int16_t sums[2]={};int dot=0;
        for(int j=0;j<32;j++) {
            const int q=(uint32_t(sub.q[j/4])>>(8*(j%4)))&255;
            assert(q>=0 && q<=31 && q==ref.code(j));
            codes|=1u<<q;
            vals[j]=int8_t((r+kb*7+j*47)%255-127);
            sums[j/16]+=vals[j];dot+=vals[j]*q;
        }
        int4 a,b;
        std::memcpy(&a,vals,16);std::memcpy(&b,vals+16,16);
        const float mn=ref.half(2)*ref.scale(true);
        const float want=ref.half(0)*(ref.scale(false)*dot)-(mn*sums[0]+mn*sums[1]);
        assert(iq::mi50_gemv::q5_dot(sub,a,b,sums)==want);
    }
    assert(scales==UINT64_MAX && mins==UINT64_MAX && codes==UINT32_MAX);
    // Expand the entire matrix in slices, including the final 128-row tile.
    constexpr int n=128;
    alignas(16) uint16_t dst[n*cols+16];
    for(bool bf:{false,true}) for(int base=0;base<rows;base+=n) {
        std::fill_n(dst,n*cols+16,0xbeef);
        auto v=view(m,base,n);
        assert(v.raw==packed.data()+base*stride && v.ld==stride && v.n==n && v.fmt==kFmtWq17);
        assert(iq::rows_wq17(v.raw,n,dst+8,bf,iq::stream));
        for(int i=0;i<8;i++)assert(dst[i]==0xbeef && dst[8+n*cols+i]==0xbeef);
        for(int r=0;r<n;r++)for(int kb=0;kb<40;kb++){
            Raw ref{raw.data()+(base+r)*stride+(kb/8)*176,kb%8};
            for(int j=0;j<32;j++)
                if (dst[8+r*cols+kb*32+j]!=rounded(ref.weight(j),bf)) {
                    std::fprintf(stderr,"row=%d col=%d bf=%d got=%x expected=%x value=%g\n",base+r,kb*32+j,int(bf),
                                 dst[8+r*cols+kb*32+j],rounded(ref.weight(j),bf),ref.weight(j));
                    std::abort();
                }
        }
    }
    raw.guards();packed.guards();
}
"""

QOPT = r"""
namespace gg { using ::pack_wq17; }
struct Finish {};
struct Scratch { alignas(16) int8_t mq[32]; float md[2]; int16_t ms[4]; } scratch_space;
int errors, fused;
bool qopt17_enabled(int id) { return id==0; }
Scratch* scratch(cudaStream_t s) { assert(s==iq::stream); return &scratch_space; }
void fail(const char*) { ++errors; }
bool qopt17(int id,float* qr,int t,const Finish&,int8_t* q,float* d,int16_t* sums,cudaStream_t s) {
    assert(!id && qr && (t==1 || t==2) && s==iq::stream);
    assert(q==scratch_space.mq && d==scratch_space.md && sums==scratch_space.ms);
    ++fused;
    return true;
}
"""

DISPATCH = r"""
void load_guard(const uint8_t* data) {
    struct { bool gguf=true; } pk;
    struct { bool mtp=false; int ahn=64; x3::Mat wq_b; } l;
    struct { int hd=512,q_lora=1280,nl=40,dim=5120; } g;
    int nm=1;
    const char* err=nullptr;
    auto load=[&] {
        l.wq_b=matrix(data);
        @LOAD@
        return true;
    };
    const int before=iq::launches;
#define REJECT(field,value) do { auto old=field; field=value; \
    assert(load() && l.wq_b.fmt==kFmtGG && iq::launches==before); field=old; } while(false)
    REJECT(pk.gguf,false);REJECT(nm,2);REJECT(l.mtp,true);REJECT(l.ahn,32);
    REJECT(g.hd,256);REJECT(g.q_lora,1024);REJECT(g.nl,39);REJECT(g.dim,4096);
    assert(load() && l.wq_b.fmt==kFmtWq17 && !err);
    sync_error=1;
    assert(!load() && err && l.wq_b.fmt==kFmtGG);
    sync_error=0;
}
void dispatch(bool enabled) {
    alignas(16) uint8_t input[32]={};
    alignas(16) int8_t x[32]={};
    alignas(16) uint16_t dst[16]={};
    float out[4]{},d[4]{};
    int16_t sums[4]{};
    auto m=matrix(input);
    assert(pack_wq17(m));
    assert(iq::launches==int(enabled) && synced==int(enabled));
    assert(m.fmt==(enabled?kFmtWq17:kFmtGG) && m.raw==input && m.K==iq::kQ5_K);
    x3::MvJob j;j.m=&m;j.y=out;j.y_cs=rows;
    iq::MvJob b;
    for(int nc=1;nc<=16;++nc) {
        j.ncol=nc;
        iq_job(b,j,x,d,sums);
        const int before=iq::launches;
        int old=iq::ordinary;
        assert(b.type==(enabled?iq::kPackedWq17:iq::kQ5_K));
        assert(iq::mv(&b,1,iq::stream));
        assert(iq::ordinary==old+!enabled && iq::launches==before+enabled);
        if(enabled) {
            assert(iq::width==(nc<=2?nc:nc<=4?4:nc<=6?6:nc<=8?8:16));
            assert(iq::grid==(nc==2?1024:4096) && iq::threads==(nc==1?64:256));
        }
    }
    assert(low_path(m));
    float qr[4]={};
    j.xf=qr;j.xf_cs=1280;
    bool launched=false;
    for(int nc:{1,2,3}) {
        int old=iq::ordinary, before=iq::launches;
        j.ncol=nc;
        assert(try_qopt17(j,iq::stream,0,qr,Finish{},launched));
        assert(launched==(nc<=2));
        assert(iq::ordinary==old+(!enabled && launched));
        assert(iq::launches==before+(enabled && launched));
    }
    assert(fused==2 && !errors);
    if(!enabled)return;
    load_guard(input);
    for(int dev:{-1,1,2,3,4}) {
        device=dev;auto other=matrix(input);
        assert(pack_wq17(other) && other.fmt==kFmtGG);
    }
    device=0;
    for(int n:{0,1,7,9,32769,32776,-8})assert(!iq::rows_wq17(input,n,dst,true,iq::stream));
    assert(!iq::rows_wq17(nullptr,8,dst,true,iq::stream));
    assert(!iq::rows_wq17(input+1,8,dst,true,iq::stream));
    assert(!iq::rows_wq17(input,8,nullptr,true,iq::stream));
    assert(!iq::rows_wq17(input,8,dst+1,true,iq::stream));
    assert(!view(m,-8,8).raw && !view(m,8,0).raw && !view(m,8,rows).raw);
    assert(!view(m,1,8).raw && !view(m,0,9).raw);
    int before=iq::launches;
    bool packed=true;
    assert(!iq::prepare_wq17(nullptr,packed) && !packed);
    assert(!iq::prepare_wq17(input+1,packed) && !packed);
#define SKIP(field,value) do { auto v=matrix(input);v.field=value; \
    assert(pack_wq17(v) && v.fmt!=kFmtWq17); } while(false)
    SKIP(fmt,0); SKIP(k,1024); SKIP(n,rows-8); SKIP(K,14); SKIP(ld,0);
    SKIP(ld,881); SKIP(raw,nullptr); SKIP(raw,input+1);
#define BAD(field,value) do { auto v=b;v.field=value; assert(!iq::mv(&v,1,iq::stream)); } while(false)
    BAD(k,1024); BAD(n,rows-8); BAD(ld,881); BAD(ncol,0); BAD(ncol,17);
    BAD(w,nullptr); BAD(xq,nullptr); BAD(xd,nullptr); BAD(xs,nullptr); BAD(y,nullptr);
    BAD(w,input+1); BAD(xq,x+1); BAD(ycs,rows-1);
    iq::Jobs jobs{{b,b}};
    assert(!pack::mv(jobs,1,1,iq::stream));
    assert(!pack::mv(jobs,0,16,iq::stream));
    assert(!iq::mv(jobs.j,2,iq::stream));
    assert(iq::launches==before);
    for(int kind:{1,2}) {
        auto other=matrix(input);
        last_error=kind==1;sync_error=kind==2;
        assert(!pack_wq17(other) && other.fmt==kFmtGG);
    }
}
int main(int argc,char** argv) {
    assert(argc==2);
    bool enabled=std::atoi(argv[1]);
    dispatch(enabled);
    if(enabled) {
        iq::launches=synced=last_error=sync_error=0;
        bit_basis();
        Matrix raw,packed;
        verify(raw,packed);
    }
}
"""


@unittest.skipUnless(shutil.which(CXX), "requires GCC or Clang with C++17 and _Float16")
class WQPack17(unittest.TestCase):
    def test_layout_and_dispatch(self):
        flags = ["-std=c++17", "-O2", "-ffp-contract=off", "-fno-strict-aliasing",
                 "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas"]
        if os.getenv("UBSAN") == "1":
            flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "wqpack17"
            subprocess.run([CXX, *flags, "-x", "c++", "-", "-o", str(binary)],
                           input=source(), text=True, check=True, timeout=120)
            for mode, sub8, gemv in [(None, "2", "3"), ("0", "2", "3"), ("01", "2", "3"),
                                     ("2", "2", "3"), ("1", "1", "3"), ("1", "2", "1"),
                                     ("1", "2", "2"), ("1", "2", "3")]:
                with self.subTest(mode=mode, sub8=sub8, gemv=gemv):
                    env = {k: v for k, v in os.environ.items() if not k.startswith("DS4_")}
                    env.update(DS4_MI50_SUB8=sub8, DS4_MI50_GEMV=gemv)
                    if mode is not None:
                        env["DS4_MI50_WQPACK17"] = mode
                    enabled = mode == "1" and sub8 == "2" and gemv == "3"
                    subprocess.run([binary, str(int(enabled))], env=env, check=True, timeout=120)


if __name__ == "__main__":
    unittest.main()
