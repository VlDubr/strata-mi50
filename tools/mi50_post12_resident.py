#!/usr/bin/env python3
"""Emit an isolated gfx906 A/B probe for the five-pick MI50 post kernel.

Run like mi50_post12.py. Both variants launch the original mx_wait_kernel
before post whenever a mapped reply exists. Its sequence is already ready.
This tests latency after CPU completion and does not model queueing.

For a fixed one-device layer, route_publish writes a nonzero plan entry
for every GPU pick. serve_lane adds CPU contributions only for missing
entries. moe_win_group groups copies of the original pointers. Neither
shared experts (sh_out) nor a hit in another row can set this row's flag.
The converse is false, e.g. a skipped pick. Keep the actual flag for any
row containing at least one zero. Do not use this experiment for other
layouts, speculative remaps or nonexclusive CPU and GPU contributions.
"""
import sys

if __package__:
    from .mi50_post12 import SRC, source as base_source
else:
    from mi50_post12 import SRC, source as base_source


def candidate():
    post = (SRC / "ds4_post_hip_decode.inc").read_text(encoding="utf-8")
    old = "const bool has_cpu = a.cpu_flag != nullptr && a.cpu_flag[t];"
    if post.count(old) != 1 or post.count("mx_post_kernel(") != 1:
        raise ValueError("update the resident probe for the current post kernel")
    return post.replace("mx_post_kernel(", "resident_post_kernel(").replace(old, """
    bool resident = true;
#pragma unroll
    for (int i = 0; i < 5; ++i) resident &= plan[i] != 0ull;
    const bool has_cpu = a.cpu_flag != nullptr && !resident && a.cpu_flag[t];""")


def source():
    def block(file, first, until):
        body = (SRC / file).read_text(encoding="utf-8")
        start = body.index(first)
        return body[start:body.index(until, start)] + "\n"

    base = base_source()
    return (base[:base.index("struct Mailbox {")] + candidate() +
            block("ds4_kernels.cuh", "constexpr int kWin =", "// tokens a window") +
            block("ds4_kernels.cuh", "constexpr int kMaxDim =", "constexpr int kAhead1") +
            block("ds4_kernels.cuh", "struct Resp {", "/// route()") +
            block("ds4_gguf.cu", "__global__ void mx_wait_kernel", "// --------") + RUN)


RUN = r"""
#include <cmath>
static_assert(kWin==16 && S==kMaxDim);

void step(int m, int T, CombArgs c, HCPost p, Resp* reply) {
    if (reply) {
        mx_wait_kernel<<<1,32>>>(&reply->seq, 1214u);
        c.cpu_flag=reply->cpu;
        c.cpu_part=reply->part[0];
    }
    if (m) resident_post_kernel<256,4><<<dim3(D/256,T),256>>>(c,p);
    else mx_post_kernel<256,4><<<dim3(D/256,T),256>>>(c,p);
}

float median(std::vector<float> v) {
    std::sort(v.begin(),v.end());
    return (v[(v.size()-1)/2]+v[v.size()/2])*0.5f;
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
    // Consecutive real response slots exercise four cache-line offsets.
    Resp *host, *mb;
    OK(hipHostMalloc((void**)&host,4*sizeof(Resp),hipHostMallocMapped|hipHostMallocPortable));
    std::memset(host,0,4*sizeof(Resp));
    OK(hipHostGetDevicePointer((void**)&mb,host,0));
    std::mt19937 rng(1214);
    auto fill=[&](auto& a){for(float& v:a) v=std::uniform_real_distribution<float>(-5,5)(rng);};
    fill(h->weight); fill(h->sh); fill(h->residual); fill(h->post); fill(h->comb);
    hipEvent_t start,end;
    OK(hipEventCreate(&start)); OK(hipEventCreate(&end));
    std::vector<float> ref(TMAX*C+32), got(ref.size());
    const float poison=std::numeric_limits<float>::quiet_NaN();
    int exact=0;
    for (int T : {1,2}) {
        const int combinations=1<<(5*T);
        for (int test=0; test<combinations+3; ++test) {
            const bool no_reply=test==combinations;
            const bool skipped=test==combinations+1;
            const bool no_shared=test==combinations+2;
            const int bits=no_reply?combinations-1:skipped?21:no_shared?0:test;
            const int first=bits&31, second=T==1?-1:bits>>5;
            fill(h->part);
            for (int t=0;t<T;++t) {
                const int mask=t?second:first;
                host->cpu[t]=mask!=31 && !skipped;
                if (host->cpu[t]) fill(host->part[t]);
                else std::fill_n(host->part[t],D,poison);
                for (int j=0;j<8;++j) {
                    // Repeated expert pointers at different ranks across rows,
                    // distinct partials, zero low bits and poisoned padding.
                    const int i=t*8+j;
                    h->plan[i]=j>=5?~0ull:((mask>>j)&1)?(U64(1+(j+t)%5)<<32):0ull;
                    if (j>=5 || !h->plan[i]) std::fill_n(h->part+i*D,D,poison);
                }
            }
            host->seq=1214u;
            for (int slot=1;slot<4;++slot) host[slot]=*host;
            OK(hipMemcpy(d,h,sizeof(Device),hipMemcpyHostToDevice));
            CombArgs c{d->plan,d->weight,d->part,nullptr,(size_t)(T==1?D:S),
                       nullptr,no_shared?nullptr:d->sh,d->tmp,D,5,D};
            HCPost p{d->residual,d->post,d->comb,d->result};
            for (int m=0;m<2;++m) {
                OK(hipMemset(d->result,0xa5,sizeof(h->result)));
                step(m,T,c,p,no_reply?nullptr:mb+(test%4));
                OK(hipGetLastError());
                OK(hipMemcpy(got.data(),d->result,sizeof(h->result),hipMemcpyDeviceToHost));
                if (!m) ref=got;
                if (memcmp(ref.data(),got.data(),sizeof(h->result))) {
                    printf("mismatch T=%d test=%d\n",T,test);
                    return 2;
                }
                for(int i=0;i<T*C;++i) if(!std::isfinite(got[i])) {
                    printf("invalid T=%d test=%d offset=%d\n",T,test,i);
                    return 3;
                }
            }
            ++exact;
            if (test>=combinations || (first!=31 && first!=21) ||
                    (T==2 && second!=31 && second!=21)) continue;
            constexpr int rounds=18, n=128;
            std::vector<float> times[2], saved;
            int wins=0;
            for (int r=0;r<rounds;++r) {
                for (int i=0;i<2;++i) {
                    const int m=(r+i)%2;
                    OK(hipEventRecord(start));
                    for(int j=0;j<n;j++) step(m,T,c,p,mb+j%4);
                    OK(hipEventRecord(end)); OK(hipEventSynchronize(end));
                    float ms; OK(hipEventElapsedTime(&ms,start,end));
                    times[m].push_back(ms*1000/n);
                }
                saved.push_back(times[0].back()-times[1].back());
                wins+=saved.back()>0;
            }
            printf("T=%d masks=%d,%d base=%.4f resident=%.4f paired_saved=%.4f us wins=%d/%d\n",
                   T,first,second,median(times[0]),median(times[1]),median(saved),wins,rounds);
        }
    }
    printf("exact=%d guarded matrices\n",exact);
    OK(hipEventDestroy(start)); OK(hipEventDestroy(end));
    OK(hipHostFree(host)); OK(hipFree(d)); delete h;
}
"""


if __name__ == "__main__":
    sys.stdout.write(source())
