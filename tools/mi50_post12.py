#!/usr/bin/env python3
"""Emit a gfx906 compare-and-time probe for MoE combine + HC post."""
from pathlib import Path
import sys

SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"


def source():
    def block(file, first, until):
        s = (SRC / file).read_text(encoding="utf-8")
        i = s.index(first)
        return s[i:s.index(until, i)] + "\n"
    return ("#include <cuda_runtime.h>\n" +
            block("ds4_gguf.cuh", "struct HCPost {", "/// x3::moe_gate_up") +
            block("ds4_gguf.cu", "__device__ __forceinline__ float combine(", "// a Q8_0 block") +
            block("ds4_gguf.cu", "struct CombArgs {", "#if defined(STRATA_USE_HIP)") +
            block("ds4_kernels.cu", "__global__ void hc_post_kernel(", "// --------") +
            (SRC / "ds4_post_hip_decode.inc").read_text(encoding="utf-8") + RUN)


RUN = r"""
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <limits>

#define OK(e) do { hipError_t err = (e); if (err != hipSuccess) { \
    fprintf(stderr, "%s: %s\n", #e, hipGetErrorString(err)); exit(1); } } while (0)

constexpr int D=5120, H=4, C=H*D, S=8192, TMAX=2;
using U64=unsigned long long;
struct Device {
    U64 plan[TMAX*8];
    float weight[TMAX*8], part[TMAX*8*D], sh[TMAX*D];
    float residual[TMAX*C], post[TMAX*8], comb[TMAX*64];
    float tmp[TMAX*D], result[TMAX*C+32];
};
struct Mailbox { float cpu[TMAX*S]; int flag[TMAX]; };

void step(int m, int T, CombArgs c, HCPost p) {
    switch (m) {
    case 0:
        mx_combine_kernel<<<dim3(D/128,T),128>>>(c);
        hc_post_kernel<<<dim3(C/256,T),256>>>(c.out,p.residual,p.post,p.comb,D,H,p.out);
        break;
#define V(mode,nt,nout) case mode: mx_post_kernel<nt,nout><<<dim3((D/nt)*(H/nout),T),nt>>>(c,p); break
    V(1,64,4); V(2,128,4); V(3,256,4); V(4,64,2); V(5,128,2); V(6,64,1);
#undef V
    }
}
int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const int id=atoi(argv[1]);
    OK(hipSetDevice(id));
    hipDeviceProp_t prop{};
    OK(hipGetDeviceProperties(&prop,id));
    if (strncmp(prop.gcnArchName,"gfx906",6) || prop.warpSize!=64) return 1;
    printf("%s GPU %d\n",prop.gcnArchName,id);
    auto h=new Device{};
    Device* d;
    OK(hipMalloc(&d,sizeof(Device)));
    Mailbox *host, *mb;
    OK(hipHostMalloc((void**)&host,sizeof(Mailbox),hipHostMallocMapped));
    OK(hipHostGetDevicePointer((void**)&mb,host,0));
    std::mt19937 rng(1214);
    auto fill=[&](auto& a){for(float& v:a) v=std::uniform_real_distribution<float>(-5,5)(rng);};
    fill(h->weight); fill(h->sh); fill(h->residual); fill(h->post); fill(h->comb);
    hipEvent_t start,end;
    OK(hipEventCreate(&start)); OK(hipEventCreate(&end));
    std::vector<float> ref(TMAX*C+32), got(ref.size());
    const float poison=std::numeric_limits<float>::quiet_NaN();
    for (int T : {1,2}) for (int test=0; test<36; ++test) {
        const int stride=T==1?D:S;
        fill(h->part); fill(host->cpu);
        for (int t=0;t<T;++t) {
            unsigned mask=test<32 ? (test+17*t)%32 : (test==32?0:test==33?31:test==34?21:31);
            host->flag[t]=mask!=31;
            if (!host->flag[t]) std::fill_n(host->cpu+stride*t,D,poison);
            for (int j=0;j<8;++j) {
                const int i=t*8+j;
                h->plan[i]=(mask>>j)&1;
                if (!h->plan[i]) std::fill_n(h->part+i*D,D,poison);
            }
        }
        OK(hipMemcpy(d,h,sizeof(Device),hipMemcpyHostToDevice));
        CombArgs c{d->plan,d->weight,d->part,test==33?nullptr:mb->cpu,(size_t)stride,
                   test==33?nullptr:mb->flag,test==32?nullptr:d->sh,d->tmp,D,5,D};
        HCPost p{d->residual,d->post,d->comb,d->result};
        for (int m=0;m<=6;++m) {
            OK(hipMemset(d->result,0xa5,sizeof(h->result)));
            step(m,T,c,p);
            OK(hipGetLastError());
            OK(hipMemcpy(got.data(),d->result,sizeof(h->result),hipMemcpyDeviceToHost));
            if (!m) ref=got;
            if (memcmp(ref.data(),got.data(),sizeof(h->result))) {
                for (int i=0;i<(int)ref.size();++i) if (memcmp(&ref[i],&got[i],4)) {
                    printf("mismatch T=%d test=%d mode=%d offset=%d expected=%a got=%a\n",T,test,m,i,ref[i],got[i]);
                    return 2;
                }
            }
        }
        if (test<33) continue;
        constexpr int rounds=9, n=128;
        std::vector<float> times[7];
        for (int r=0;r<rounds;r++) for (int i=0;i<7;i++) {
            int m=(r+i)%7;
            OK(hipEventRecord(start));
            for(int j=0;j<n;j++) step(m,T,c,p);
            OK(hipEventRecord(end)); OK(hipEventSynchronize(end));
            float ms; OK(hipEventElapsedTime(&ms,start,end)); times[m].push_back(ms*1000/n);
        }
        for (int m=0;m<7;m++) {
            auto& v=times[m]; std::sort(v.begin(),v.end());
            printf("T=%d host=%d mode=%d median=%.4f min=%.4f max=%.4f us\n",T,test-33,m,v[rounds/2],v.front(),v.back());
        }
    }
    printf("exact=432 guarded matrices\n");
    OK(hipHostFree(host)); OK(hipFree(d)); delete h;
}
"""


if __name__ == "__main__":
    sys.stdout.write(source())
