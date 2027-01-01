#!/usr/bin/env python3
"""Emit a gfx906 HIP comparison of mailbox waits for MoE combine + HC post.

Generate and compile like mi50_post12.py with -pthread. The stagepack
column uses the production kernel and release word. The bypass column
requires fixed placement and a host-side drain at pipeline exit. Times
measure an already-published reply. Separately test delayed publication
with stale flags and poisoned CPU partials in each reused reply slot.
"""
import sys

if __package__:
    from .mi50_post12_resident import SRC, source as resident_source
else:
    from mi50_post12_resident import SRC, source as resident_source


STEP = r"""
// One poller per workgroup. All five plan pointers are uniform across
// the block, so every thread takes the same branch around the barrier.
// Bypass is valid only for a fixed, exclusive device/CPU placement.
// It also requires the host to retire pending requests at pipeline exit.
template<bool Bypass>
struct WaitPostArgs : CombArgs {
    const unsigned* seq;
    unsigned ready;

    __device__ __forceinline__ void await_reply(const unsigned long long (&plan)[5]) {
        if constexpr (Bypass) {
            bool resident = true;
#pragma unroll
            for (int i = 0; i < 5; ++i) resident &= plan[i] != 0ull;
            if (resident) {
                cpu_flag = nullptr;
                return;
            }
        }
        if (threadIdx.x == 0) {
            while (*(const volatile unsigned*) seq != ready) __nanosleep(200);
            __threadfence_system();
        }
        __syncthreads();
    }
};

// For each slot, seq % kRing is fixed. With kRing a multiple of eight
// the bottom three bits can be replaced by a nonzero tag and two flags.
// The tag distinguishes the first use of slots 1..7 from empty memory.
// The host must publish this word on every use, including other window
// sizes, to keep generations unique across sequence wrap.
struct PackedPostArgs : CombArgs {
    const int* state;
    unsigned ready;

    __device__ __forceinline__ void await_reply(const unsigned long long (&)[5]) {
        __shared__ int flags[2];
        const int t = blockIdx.y;
        if (threadIdx.x == 0) {
            const unsigned tag = (ready & ~7u) | 4u;
            unsigned bits;
            while (((bits = *(const volatile int*) state) & ~3u) != tag) __nanosleep(200);
            __threadfence_system();
            flags[t] = (bits >> t) & 1u;
        }
        __syncthreads();
        cpu_flag = flags;
    }
};


__global__ void mx_stage13_plain(const unsigned* seq, unsigned ready,
                                 const int* cpu, int T, int* flags) {
    if (threadIdx.x != 0) return;
    while (*(const volatile unsigned*) seq != ready) __nanosleep(200);
    __threadfence_system();
    flags[0] = cpu[0];
    if (T == 2) flags[1] = cpu[1];
}

#include <atomic>
#include <chrono>
#include <thread>
static_assert(kRing % 8 == 0);
unsigned packed(unsigned s, int T, const Resp& reply) {
    return hc_reply_word(s,T,reply.cpu);
}
constexpr int modes=7;
int* staged;
void step(int m, int T, CombArgs c, HCPost p, Resp* reply, unsigned seq=1214u) {
    const dim3 grid(D/256,T);
    if (reply) {
        c.cpu_flag=reply->cpu;
        c.cpu_part=reply->part[0];
        if (m < 2) mx_wait_kernel<<<1,32>>>(&reply->seq, seq);
        else if (m==2) {
            WaitPostArgs<false> a{c,&reply->seq,seq};
            wait_post_kernel<256,4,WaitPostArgs<false>><<<grid,256>>>(a,p);
            return;
        } else if (m==3) {
            WaitPostArgs<true> a{c,&reply->seq,seq};
            wait_post_kernel<256,4,WaitPostArgs<true>><<<grid,256>>>(a,p);
            return;
        } else if (m==4) {
            PackedPostArgs a{c,reply->pad,seq};
            wait_post_kernel<256,4,PackedPostArgs><<<grid,256>>>(a,p);
            return;
        } else {
            if (m==5) mx_stage13_plain<<<1,32>>>(&reply->seq,seq,reply->cpu,T,staged);
            else mx_stage13_kernel<<<1,32>>>(reply->pad,hc_reply_tag(seq),T,staged);
            c.cpu_flag=staged;
        }
    }
    if (m==1) resident_post_kernel<256,4><<<grid,256>>>(c,p);
    else mx_post_kernel<256,4><<<grid,256>>>(c,p);
}
"""

DELAYED = r"""
            if (no_reply || (!skipped && !no_shared &&
                    ((first!=31 && first!=21) || (T==2 && second!=31 && second!=21)))) continue;
            // Prime the CPU flags with the opposite answer and leave
            // the entire buffer stale until the publication below.
            for (int m=0;m<modes;++m) for (int slot=1;slot<4;++slot) {
                Resp* r=host+slot;
                // Empty first slot, signed boundary and final generation.
                const unsigned seq=slot==1 ? 1u : slot==2 ? 0x80000000u : 0xffffffffu;
                r->seq=slot==1 ? 0u : seq-kRing;
                for (int t=0;t<T;++t) {
                    r->cpu[t]=!host->cpu[t];
                    std::fill_n(r->part[t],D,poison);
                }
                r->pad[0]=slot==1 ? 0 : packed(r->seq,T,*r);
                OK(hipMemset(d->result,0xa5,sizeof(h->result)));
                std::atomic<bool> armed{false};
                std::thread publish([&]{
                    while (!armed.load(std::memory_order_acquire)) std::this_thread::yield();
                    std::this_thread::sleep_for(std::chrono::microseconds(250*slot));
                    for (int t=0;t<T;++t) {
                        if (host->cpu[t]) std::copy_n(host->part[t],D,r->part[t]);
                        r->cpu[t]=host->cpu[t];
                    }
                    std::atomic_thread_fence(std::memory_order_release);
                    *(volatile unsigned*)&r->seq=seq;
                    *(volatile int*)&r->pad[0]=packed(seq,T,*r);
                });
                armed.store(true,std::memory_order_release);
                step(m,T,c,p,mb+slot,seq);
                OK(hipGetLastError());
                OK(hipMemcpy(got.data(),d->result,sizeof(h->result),hipMemcpyDeviceToHost));
                publish.join();
                r->seq=host->seq;
                r->pad[0]=host->pad[0];
                if (memcmp(ref.data(),got.data(),sizeof(h->result))) {
                    printf("stale reply T=%d test=%d mode=%d slot=%d\n",T,test,m,slot);
                    return 4;
                }
                ++delayed;
            }
            if (test>=combinations) continue;
            constexpr int rounds=3*modes, n=128;
            std::vector<float> times[modes], saved[modes];
            int wins[modes]={};
            for (int r=0;r<rounds;++r) {
                for (int i=0;i<modes;++i) {
                    const int m=(r+i)%modes;
                    OK(hipEventRecord(start));
                    for(int j=0;j<n;j++) step(m,T,c,p,mb+j%4);
                    OK(hipEventRecord(end)); OK(hipEventSynchronize(end));
                    float ms; OK(hipEventElapsedTime(&ms,start,end));
                    times[m].push_back(ms*1000/n);
                }
                for(int m=1;m<modes;++m) {
                    saved[m].push_back(times[0].back()-times[m].back());
                    wins[m]+=saved[m].back()>0;
                }
            }
            printf("T=%d masks=%d,%d us base=%.4f",T,first,second,median(times[0]));
            const char* names[]={"base","resident","fused","bypass","packed","stage","stagepack"};
            for(int m=1;m<modes;++m)
                printf(" %s=%.4f saved=%+.4f wins=%d/%d",names[m],median(times[m]),
                       median(saved[m]),wins[m],rounds);
            puts("");
        }
    }
    printf("exact=%d guarded matrices, delayed=%d\n",exact,delayed);
    OK(hipFree(staged));
"""


def source():
    # Share the exhaustive fixtures, reference post, and real mailbox
    # definitions with the preceding experiment. Fail on harness drift.
    code = resident_source()
    before = code[:code.index("void step(")]
    # Only the rejected per-block variants need to modify the post body.
    # Keep the regular kernel intact for baseline and staged measurements.
    post = (SRC / "ds4_post_hip_decode.inc").read_text(encoding="utf-8")
    dynamic = post.replace("template<int NT, int Outputs>", "template<int NT, int Outputs, class Args>")
    dynamic = dynamic.replace("mx_post_kernel(const CombArgs a", "wait_post_kernel(Args a")
    dynamic = dynamic.replace("const bool has_cpu =", "a.await_reply(plan);\n    const bool has_cpu =")
    if dynamic.count("wait_post_kernel(") != 1 or dynamic.count("a.await_reply(") != 1:
        raise ValueError("update the wait probe for the current post kernel")
    fixture = code[code.index("float median("):code.index("            if (test>=combinations")]
    tail = code[code.index("    OK(hipEventDestroy(start))"):]
    if any(fixture.count(s) != 1 for s in ("m<2;", "int exact=0;", "host->seq=1214u;")):
        raise ValueError("update the wait probe for the current resident fixture")
    fixture = fixture.replace("m<2;", "m<modes;").replace(
        "int exact=0;", "int exact=0, delayed=0; OK(hipMalloc(&staged,2*sizeof(int)));")
    fixture = fixture.replace("host->seq=1214u;", "host->seq=1214u; host->pad[0]=packed(1214u,T,*host);")
    wait = (SRC / "ds4_wait13.inc").read_text(encoding="utf-8")
    header = (SRC / "ds4_kernels.cuh").read_text(encoding="utf-8")
    ring = header[header.index("constexpr int kRing ="):header.index("constexpr int kMaxDim =")]
    return before + ring + wait + dynamic + STEP + fixture + DELAYED + tail


if __name__ == "__main__":
    sys.stdout.write(source())
