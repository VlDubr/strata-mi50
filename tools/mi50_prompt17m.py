#!/usr/bin/env python3
"""Replay inverse RoPE, FP8 rounding and rows_f16 with actual production kernels.

python3 -B tools/mi50_prompt17m.py --host-test --emit /tmp/prompt17m.cu
hipcc -std=c++17 -O3 -x hip --offload-arch=gfx906 -DSTRATA_USE_HIP=1 \
 -DSTRATA_EXPERIMENTAL_GFX906=1 -Iengine/include/strata/hip_compat -Iengine/include \
 -Iengine/src/dsv41_mi50 -Iengine/third_party/ggml /tmp/prompt17m.cu -o /tmp/prompt17m
for i in 0 1 2 3; do DS4_MI50_PROMPT17M=1 timeout 60s /tmp/prompt17m "$i" || exit 1; done
"""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import mi50_qkring17 as replay
from mi50_att17 import SRC, part


def kernels():
    return (replay.common().split("namespace ring17 {")[0]
            + (SRC / "ds4_prompt17m.inc").read_text(encoding="utf-8"))


def host_test():
    from test_mi50_publish import CPU
    from test_mi50_qslice17 import MOCK
    sim = CPU.replace("struct Index { int x; }", "struct Index { int x, y, z; }")
    sim = sim.replace("threads == 1 || threads == 512 || threads == 1024", "threads==256")
    sim = sim.replace("blocks <= kWin", "blocks <= 512")
    source = replay.INCLUDES + sim + replay.HOST + MOCK + HALF + kernels() + HOST
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "check"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-ffp-contract=off",
                        "-x", "c++", "-", "-o", str(exe)], input=source, text=True, check=True, timeout=60)
        for flag in ("", "01", "1"):
            subprocess.run([exe], env=dict(os.environ, DS4_MI50_PROMPT17M=flag), check=True, timeout=60)


HALF = r"""
static _Float16 __float2half_rn(float x){return (_Float16)x;}
static uint16_t __half_as_ushort(_Float16 x){uint16_t v;std::memcpy(&v,&x,2);return v;}
"""

HOST = r"""
int main() {
    std::mt19937 rng(173);
    float freq[64];
    for (auto& f:freq) f=(1+rng()%1000)*0.001f;
    const size_t n=2*32768;
    std::vector<float> x(n+64, -123.0f);
    std::vector<uint16_t> out(n+64,0xa55a);
    Finish f;
    f.freqs=freq; f.pos=262142; f.vpp=64; f.rd=64; f.quant=1; f.inverse=1;
    auto run=[&](int id,int rows){return prompt17m(id,x.data()+32,out.data()+32,rows,f,nullptr);};
    if (std::strcmp(std::getenv("DS4_MI50_PROMPT17M"),"1")) {
        assert(!run(0,2)); return 0;
    }
    for (int id:{1,2,3,4,-1}) assert(!run(id,2));
    for (int rows:{-1,0,769}) assert(!run(0,rows));
    f.pos=INT32_MAX;assert(!run(0,2));f.pos=262142;
    f.rd=33;assert(!run(0,2));f.rd=64;
    f.use_pos_row=1;assert(!run(0,2));f.use_pos_row=0;
    f.inverse=0;assert(!run(0,2));f.inverse=1;
    f.quant=2;assert(!run(0,2));f.quant=1;
    assert(!prompt17m(0,x.data(),reinterpret_cast<uint16_t*>(x.data()+8),2,f,nullptr));
    assert(!prompt17m(0,x.data(),reinterpret_cast<uint16_t*>(freq),2,f,nullptr));
    assert(!launches);
    for(int rd:{32,64,128}) {
        f.rd=rd;
        for(size_t i=32;i<n+32;++i) {
            float v=float(int(rng()%2049)-1024)/512.f;
            x[i]=(i/32)%4==0?v*1.e-7f:(i/32)%4==1?v*8192.f:(i/32)%4==2?(i%2?-0.f:0.f):v;
        }
        auto input=x, ref=x;
        auto expected=out;
        launches=0;
        strata_ds4_launch(finish_kernel<false>,128,256,0,nullptr,ref.data()+32,512,512LL,f);
        for(size_t i=32;i<n+32;i++)expected[i]=__half_as_ushort(__float2half_rn(ref[i]));
        assert(run(0,2) && launches==2);
        assert(!std::memcmp(x.data(),input.data(),x.size()*4) && expected==out);
    }
    puts("CPU exact with guards, positions, flags, overlap and invalid devices");
}
"""


def gpu():
    launcher = (SRC / "ds4_launch.h").read_text(encoding="utf-8")
    vendor = (SRC / "vendor/exl3.cu").read_text(encoding="utf-8")
    return (replay.INCLUDES + "\n#include <cuda_runtime.h>\n#include <cuda_fp16.h>\nconstexpr int kWin=16;\n"
            + part(launcher, "template <class... KA", "// (the Metal") + kernels()
            + part(vendor, "__global__ void rows_f16_kernel", "// ---------------------------------------------------------------- the prompt path")
            + GPU)


GPU = r"""
#define OK(expr) do { hipError_t e=(expr); if(e!=hipSuccess){ \
    fprintf(stderr,"%s: %s\n",#expr,hipGetErrorString(e));return 2;} }while(0)
__global__ void fill17(float* x,int n,unsigned seed) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    unsigned u=unsigned(i)+seed;
    u=(u^(u>>16))*0x7feb352du;
    u=(u^(u>>15))*0x846ca68bu;
    float v=float(int((u^(u>>16))&65535)-32768)/8192.f;
    if(seed==17) {
        int kind=(i/32)&7;
        if(!kind)v=(i&1)?-0.f:0.f;
        if(kind==1)v*=1.e-8f;
        if(kind==2)v*=8192.f;
        if(kind==3)v=(i%32==0)?448.f:float((i&31)*2+1)*0.0625f;
    }
    x[i]=v;
}
int main(int argc,char** argv){
    if(argc!=2 || std::strlen(argv[1])!=1 || *argv[1]<'0' || *argv[1]>'3')return 1;
    const int id=*argv[1]-'0';
    OK(hipSetDevice(id));
    constexpr int pad=32, cap=768*32768;
    float *x,*tmp,*freq;
    uint16_t *ref,*got;
    OK(hipMalloc(&x,cap*4));OK(hipMalloc(&tmp,cap*4));OK(hipMalloc(&freq,64*4));
    OK(hipMalloc(&ref,(cap+2*pad)*2));OK(hipMalloc(&got,(cap+2*pad)*2));
    hipEvent_t a,b;OK(hipEventCreate(&a));OK(hipEventCreate(&b));
    int exact=0;
    struct Shape {int na,pos;};
    const Shape shapes[]={{768,0},{745,2304},{710,131072-710},{768,196608-768},
                          {743,2304},{741,262040-741}};
    for(int rd:{32,64,128}){
        float host[64];
        for(int i=0;i<64;i++)host[i]=std::pow(10000.f,-2.f*i/rd);
        OK(hipMemcpy(freq,host,sizeof(host),hipMemcpyHostToDevice));
        for(auto shape:shapes){
            const int na=shape.na,n=na*32768;
            Finish f;f.rd=rd;f.pos=shape.pos;f.vpp=64;f.freqs=freq;f.inverse=1;f.quant=1;
            const size_t bytes=(n+2*pad)*2;
            std::vector<uint16_t> v(bytes/2),w(bytes/2);
            auto launch=[&](int mode){
                if(mode) {
                    if(!prompt17m(id,tmp,got+pad,na,f,nullptr)){fprintf(stderr,"dispatch refused\n");std::exit(3);}
                } else {
                    strata_ds4_launch(finish_kernel<false>,na*64,256,0,nullptr,tmp,512,512LL,f);
                    strata_ds4_launch(rows_f16_kernel,dim3(8,na),256,0,nullptr,tmp,32768,nullptr,32768,ref+pad);
                }
            };
            for(unsigned seed:{17u,1214u}){
                strata_ds4_launch(fill17,n/256,256,0,nullptr,x,n,seed);
                OK(hipGetLastError());
                OK(hipMemset(ref,0xa5,bytes));OK(hipMemset(got,0xa5,bytes));
                OK(hipMemset(got+pad,0x5a,n*2));
                for(int mode:{0,1}){
                    OK(hipMemcpy(tmp,x,n*4,hipMemcpyDeviceToDevice));
                    launch(mode);OK(hipGetLastError());
                }
                OK(hipMemcpy(v.data(),ref,bytes,hipMemcpyDeviceToHost));
                OK(hipMemcpy(w.data(),got,bytes,hipMemcpyDeviceToHost));
                for(size_t i=0;i<v.size();i++)if(v[i]!=w[i]||((i<pad||i>=pad+n)&&w[i]!=0xa5a5)){
                    fprintf(stderr,"mismatch gpu=%d rd=%d n=%d seed=%u index=%zu\n",id,rd,na,seed,i);
                    return 4;
                }
                ++exact;
            }
            std::vector<float> times[2];
            for(int r=0;r<12;r++)for(int j=0;j<2;j++){
                const int mode=j^(r&1);
                OK(hipMemcpy(tmp,x,n*4,hipMemcpyDeviceToDevice));
                OK(hipEventRecord(a));launch(mode);OK(hipEventRecord(b));
                OK(hipEventSynchronize(b));OK(hipGetLastError());
                float ms;OK(hipEventElapsedTime(&ms,a,b));
                if(!(ms>0 && std::isfinite(ms)))return 5;
                if(r>=2)times[mode].push_back(ms*1000);
            }
            for(auto& t:times)std::sort(t.begin(),t.end());
            float base=(times[0][4]+times[0][5])*0.5f, fused=(times[1][4]+times[1][5])*0.5f;
            printf("gpu=%d rd=%d na=%d pos=%d base_us=%.2f fused_us=%.2f saving_pct=%.2f\n",
                   id,rd,na,f.pos,base,fused,100.f*(base-fused)/base);
        }
    }
    OK(hipEventDestroy(a));OK(hipEventDestroy(b));OK(hipFree(x));OK(hipFree(tmp));
    OK(hipFree(freq));OK(hipFree(ref));OK(hipFree(got));
    printf("PASS prompt17m gfx906 gpu=%d exact=%d/36\n",id,exact);
}
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-test", action="store_true")
    parser.add_argument("--emit", type=Path)
    args = parser.parse_args()
    if args.host_test:
        host_test()
    if args.emit:
        args.emit.write_bytes(gpu().encode())
    if not args.host_test and not args.emit:
        parser.error("Use --host-test or --emit FILE")
