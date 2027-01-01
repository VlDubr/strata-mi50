#!/usr/bin/env python3
"""Check post dispatch and mailbox flags with serial CPU workgroups.

Run mi50_wait13.py on a GPU to cover actual concurrent publication and
visibility. CPU emulation checks guards, wait counts and output bits.
"""
import os
from pathlib import Path
import subprocess
import tempfile

if __package__:
    from .mi50_post12_test import SRC, harness as post_harness
else:
    from mi50_post12_test import SRC, harness as post_harness


HEADER = r"""
#include <atomic>
#include <cstdint>
int staged, separate, fences;
void __threadfence_system() { ++fences; }
void __nanosleep(unsigned) { assert(false && "unexpected generation"); }
"""

PRELUDE = r"""
static Resp reply;
void test_generations() {
    unsigned previous[kRing]={};
    reply.pad[1]=27;
    for (unsigned base : {0u,0x7fffff00u,0xfffffe00u}) {
        for (unsigned i=1;i<=3*kRing;++i) {
            unsigned seq=base+i;
            if (!seq) continue;
            const unsigned tag=hc_reply_tag(seq);
            assert(tag && previous[seq%kRing]!=tag);
            previous[seq%kRing]=tag;
            for (int T : {1,2,kWin}) for (int mask=0;mask<4;++mask) {
                reply.cpu[0]=mask&1;
                reply.cpu[1]=mask&2;
                reply.pad[0]=0;
                publish(reply,seq,T,false);
                assert(reply.seq==seq && !reply.pad[0]);
                publish(reply,seq,T,true);
                assert(reply.seq==seq && reply.pad[1]==27);
                assert(unsigned(reply.pad[0])==(tag | unsigned(mask & (T==1 ? 1 : 3))));
            }
        }
    }
}

int main() {
    test_generations();
    const bool enabled=!std::strcmp(std::getenv("DS4_MI50_HC_WAIT"),"1");
    int scratch[2];
    auto check=[&](CombArgs in,int T,HCPost* next,const unsigned* ptr,unsigned val,int* flags,bool expected) {
        separate=staged=fences=0;
        scratch[0]=scratch[1]=-1;
        const int* original=in.cpu_flag;
        wait_and_combine(in,T,next,1,ptr,val,flags);
        assert(staged==expected && separate==int(ptr && !expected));
        assert(in.cpu_flag==(expected ? flags : original));
        if (run) {
            assert(fences==int(ptr!=nullptr));
            if (expected) {
                assert(flags[0]==reply.cpu[0]);
                assert(flags[1]==(T==2 ? reply.cpu[1] : -1));
            }
        }
    };
"""

GUARDS = r"""
            next.packed_state=enabled ? reply.pad : nullptr;
            auto invoke=[&](CombArgs in,const unsigned* ptr,unsigned val,int* flags,bool stage) {
                next.applied=false;
                check(in,T,p?&next:nullptr,ptr,val,flags,stage);
                assert(fused==expected && next.applied==expected);
            };
            invoke(c,&reply.seq,1u,scratch,expected && enabled);
            invoke(c,nullptr,1u,scratch,false);
            invoke(c,&reply.seq,0u,scratch,false);
            invoke(c,&reply.seq,1u,nullptr,false);
            auto missing=c;
            missing.cpu_flag=nullptr;
            invoke(missing,&reply.seq,1u,scratch,false);
            missing=c;
            missing.cpu_part=nullptr;
            invoke(missing,&reply.seq,1u,scratch,false);
            next.packed_state=reply.pad+1;
            invoke(c,&reply.seq,1u,scratch,false);
            next.packed_state=nullptr;
            invoke(c,&reply.seq,1u,scratch,false);
"""

CHECK = r"""
        const unsigned seq=mask==0 ? 1u : mask==1 ? 0x80000000u : 0xffffffffu;
        for(int t=0;t<T;++t) reply.cpu[t]=m.flag[t];
        publish(reply,seq,T,enabled);
        dest.packed_state=enabled ? reply.pad : nullptr;
        bool expect_stage=false;
#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
        expect_stage=enabled && c.cpu_flag;
#endif
        // The post must take staged flags from the device scratch.
        if (expect_stage) for (int t=0;t<T;++t) m.flag[t]=!m.flag[t];
        check(c,T,&dest,&reply.seq,seq,scratch,expect_stage);
"""


def harness():
    gg = (SRC / "ds4_gguf.cu").read_text(encoding="utf-8")
    wait = (SRC / "ds4_wait13.inc").read_text(encoding="utf-8")
    dispatch = gg[gg.index("__global__ void mx_wait_kernel"):gg.index("// -----", gg.index("void wait_and_combine("))]
    model = (SRC / "ds4_model.cu").read_text(encoding="utf-8")
    start = model.index("static_assert(kRing % 8")
    stores = model[start:model.index("done[slot] = 1;", start)]
    k = (SRC / "ds4_kernels.cuh").read_text(encoding="utf-8")
    mailbox = (k[k.index("constexpr int kWin ="):k.index("// tokens a window")] +
               k[k.index("constexpr int kRing ="):k.index("constexpr int kAhead1")] +
               k[k.index("struct Resp {"):k.index("/// route()")])
    publish = ("namespace gg { using ::hc_reply_word; }\n"
               "void publish(Resp& rp,unsigned s,int T,bool packed_replies) {\n" + stores + "}\n")
    result = post_harness()
    substitutions = {
        "#define __forceinline__ inline": HEADER + "#define __forceinline__ inline",
        "fused = sizeof...(args)==2;": """
        if (threads==32) {
            if (sizeof...(args)==2) ++separate;
            else ++staged;
        }
        fused = sizeof...(args)==2 && threads!=32;""",
        "int main() {": mailbox + publish + wait + dispatch + PRELUDE,
        "launch_combine(c,T,p?&next:nullptr,1);": GUARDS,
        "launch_combine(c,T,&dest,1);": CHECK,
        "guards=168": "guards=8x168 generations=ok",
    }
    for old, new in substitutions.items():
        if result.count(old) != 1:
            raise ValueError(f"update the wait test for the current post fixture at {old}")
        result = result.replace(old, new)
    return result


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        binary = Path(work) / "wait13"
        for flags in ([], ["-DSTRATA_USE_HIP", "-DSTRATA_EXPERIMENTAL_GFX906"]):
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                            "-fsanitize=undefined", "-fno-sanitize-recover=all", *flags,
                            "-x", "c++", "-", "-o", str(binary)], input=harness(), text=True, check=True)
            for mode in ("0", "1"):
                subprocess.run([str(binary)], env=dict(os.environ, DS4_MI50_HC_WAIT=mode),
                               check=True, timeout=30)
