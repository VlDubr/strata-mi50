#!/usr/bin/env python3
"""Emit a gfx906 parity and timing test for DeepSeek's two HC sublayers."""
from pathlib import Path
import sys

SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"


def source():
    kernels = (SRC / "ds4_kernels.cu").read_text(encoding="utf-8")
    def section(start, end):
        a = kernels.index(start)
        return kernels[a:kernels.index(end, a)]
    return ("#include <cuda_runtime.h>\n#include <cfloat>\n" +
            section("__device__ __forceinline__ float warp_sum", "// 2^ceil") +
            section("template<int Offset, bool Fast>", "#if defined(STRATA_USE_HIP)") +
            (SRC / "ds4_hc_hip_decode.inc").read_text(encoding="utf-8") + RUN)


RUN = r"""
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <cstring>

#define OK(e) do { hipError_t err = (e); if (err != hipSuccess) { \
    fprintf(stderr, "%s: %s\n", #e, hipGetErrorString(err)); exit(1); } } while (0)
constexpr int D=5120, H=4, M=24, B=2, C=H*D;
constexpr int N=B*(D+8*2+32+64+1);
constexpr float eps=1e-6f;

void step(int mode, int T, int iters, const float* in, float* out) {
    auto h=in, fn=h+C*B, scale=fn+M*C, base=scale+4, prev=base+M, norm=prev+B*8;
    auto mix=out, pre=mix+32*B, post=pre+8*B, comb=post+8*B, x=comb+64*B;
    auto cnt=(unsigned*)(x+D*B);
    if (!mode) {
        hc_mix_split_kernel<<<dim3(M,T),1024>>>(h,fn,C,eps,mix,cnt,scale,base,H,iters,eps,pre,post,comb);
        hc_pre_norm_kernel<<<T,1024>>>(h,prev,norm,D,H,eps,x);
    } else if (mode==1) {
        hc_decode_kernel<true><<<dim3(M+1,T),1024>>>(h,fn,eps,mix,cnt,scale,base,iters,eps,pre,post,comb,prev,norm,x);
    } else {
        hc_decode_kernel<false><<<dim3(M+1,T),1024>>>(h,fn,eps,mix,cnt,scale,base,iters,eps,pre,post,comb,prev,norm,x);
        hc_split_kernel<<<T,32>>>(mix,scale,base,H,iters,eps,pre,post,comb);
    }
}
int main(int argc, char** argv) {
    if (argc != 2) return 1;
    int id=atoi(argv[1]);
    OK(hipSetDevice(id));
    hipDeviceProp_t prop{};
    OK(hipGetDeviceProperties(&prop,id));
    if (strncmp(prop.gcnArchName,"gfx906",6) || prop.warpSize!=64) return 1;
    printf("%s GPU %d\n",prop.gcnArchName,id);
    std::mt19937 rng(1214);
    std::vector<float> in(C*B+M*C+4+M+B*8+D), ref(N+32), got(N+32);
    float *d, *out;
    OK(hipMalloc(&d,in.size()*4));
    OK(hipMalloc(&out,ref.size()*4));
    hipEvent_t start,end;
    OK(hipEventCreate(&start)); OK(hipEventCreate(&end));
    for (int T : {1,2}) {
        for (int s=0; s<40; ++s) {
            for (float& x : in) x=std::uniform_real_distribution<float>(-1,1)(rng);
            for (int i=0;i<C*B;i++) in[i]*=s==0?0.0f:(s%2?0.1f:3.0f);
            OK(hipMemcpy(d,in.data(),in.size()*4,hipMemcpyHostToDevice));
            for (int mode : {0,1,2}) {
                OK(hipMemset(out,0xa5,ref.size()*4));
                OK(hipMemset(out+N-B,0,B*4));
                for (int u=0;u<3;u++) step(mode,T,s%5?20:1,d,out);
                OK(hipGetLastError());
                OK(hipMemcpy(got.data(),out,got.size()*4,hipMemcpyDeviceToHost));
                if (!mode) ref=got;
                if (memcmp(ref.data(),got.data(),ref.size()*4)) {
                    for (int i=0;i<(int)ref.size();i++) if (memcmp(&ref[i],&got[i],4)) {
                        printf("mismatch T=%d seed=%d mode=%d offset=%d expected=%a got=%a\n",T,s,mode,i,ref[i],got[i]);return 2;
                    }
                }
            }
        }
        constexpr int rounds=11, n=256;
        std::vector<float> times[3];
        for (int r=0;r<rounds;r++) for (int i=0;i<3;i++) {
            int m=(r+i)%3;
            OK(hipEventRecord(start));
            for(int j=0;j<n;j++) step(m,T,20,d,out);
            OK(hipEventRecord(end)); OK(hipEventSynchronize(end));
            float ms; OK(hipEventElapsedTime(&ms,start,end)); times[m].push_back(ms*1000/n);
        }
        for (int m=0;m<3;m++) {
            auto& v=times[m]; std::sort(v.begin(),v.end());
            printf("T=%d mode=%d exact=40 median=%.4f min=%.4f max=%.4f us\n",T,m,v[rounds/2],v.front(),v.back());
        }
    }
}
"""


if __name__ == "__main__":
    sys.stdout.write(source())
