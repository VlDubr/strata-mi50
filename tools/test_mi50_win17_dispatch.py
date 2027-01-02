#!/usr/bin/env python3
"""Replay production WIN17 dispatch on a host with mocked device entry points.

CXX=g++ UBSAN=1 python3 tools/test_mi50_win17_dispatch.py
CXX=clang++ UBSAN=1 python3 tools/test_mi50_win17_dispatch.py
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


def probe():
    def extract(path, start, end="\n}"):
        text = (SRC / path).read_text(encoding="utf-8")
        pos = text.index(start)
        return text[pos:text.index(end, pos) + len(end)]

    def struct(path, name):
        return extract(path, "struct " + name + " {", "\n};")

    ex = ENGINE / "include/strata/dsv41/exl3.hpp"
    gg = "ds4_gguf.cu"
    iq = "ds4_iq.cu"
    return "\n".join([
        PRE,
        "namespace x3 {", struct(ex, "ExpertLayout"), struct(ex, "WinArgs"), "}",
        struct(gg, "MxArgs"), struct(gg, "CombArgs"),
        extract("ds4_gguf.cuh", "inline int expert_type("),
        "namespace iq {", struct("ds4_iq.cuh", "Args"),
        "[[maybe_unused]] " + extract("ds4_iq.cuh", "constexpr int kQ2_K =", ";"),
        "#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)",
        "namespace mi50_iq {",
        extract("ds4_iq_hip_mi50.inc", "constexpr int kDim =", ";"),
        extract("ds4_iq_hip_mi50.inc", "static int mode("),
        extract("ds4_expert13.inc", "static bool expert13("), "}",
        "namespace mi50_iq17 {", extract("ds4_iq17_expert.hpp", "static bool enabled("), "}",
        extract(iq, "static int win_ne_cap("), extract(iq, "static bool mi50_decode("),
        extract(iq, "bool use_win17("), "#endif", "}",
        MOCK,
        extract(gg, "bool mx_geometry("), extract(gg, "bool iq_args("),
        extract(gg, "bool iq_q8k("), extract(gg, "void iq_act_quant("),
        struct("ds4_gguf.cuh", "RTQ17"), extract(gg, "static bool matches_rtq17("),
        extract(gg, "bool win_experts("), MAIN,
    ])


PRE = r"""
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

constexpr int BN=64, kMaxEmbd=8192, kMaxEnt=16, kMxBlock=32, kTypeMXFP4=39;
using cudaStream_t = int;
enum { stream=73, cudaSuccess=0 };
struct HCPost { bool applied=true; float *residual{}, *post{}, *comb{}, *out{}; } post;
std::atomic<int> g_errors{0};
int device=0;
struct cudaDeviceProp { const char* gcnArchName; };
int cudaGetDevice(int* d) { *d=device; return device == -2; }
int cudaGetDeviceProperties(cudaDeviceProp* p, int d) {
    const char* arch[]={"gfx906","gfx906:xnack-","gfx9060","gfx908","gfx906a"};
    if (d == 5) return 1;
    p->gcnArchName=arch[d];
    return 0;
}
"""

MOCK = r"""
x3::WinArgs a;
std::string calls;
namespace strata::dsv41k::glmf {
struct MoeWin {} pending;
void moe_win_group(const MoeWin& p, int s) {
    assert(&p==&pending && s==stream);
    calls+='G';
}
}
struct Scratch {
    int8_t xq[1], hq[1];
    float xd[1], hd[1];
    int staged_flags() const { return 61; }
} sc;
bool available=true;
Scratch* scratch(int s) { assert(s==stream); return available ? &sc : nullptr; }

void quant(const float* x, size_t stride, int rows, int k, int8_t* q, float* d, int s, int active) {
    assert(s==stream);
    if (x==a.x) {
        assert(stride==a.x_stride && rows==a.T && k==a.n_embd && active==8);
        assert(q==sc.xq && d==sc.xd);
    } else {
        assert(x==a.h && stride==size_t(a.n_ff) && rows==a.T*8 && k==a.n_ff && active==a.k);
        assert(q==sc.hq && d==sc.hd);
    }
}
void q8_quant(const float* x,size_t l,int n,int k,int8_t* q,float* d,int s,int16_t* sums=nullptr,int active=8) {
    assert(!sums);
    quant(x,l,n,k,q,d,s,active);
    calls+=x==a.x ? 'X' : 'H';
}
void q8k_quant(const float* x,size_t l,int n,int k,int8_t* q,float* d,int s,int active) {
    quant(x,l,n,k,q,d,s,active);
    calls+=x==a.x ? 'x' : 'h';
}
template<class A> void verify(const A& v, int groups, int t, int s) {
    assert(groups==a.k*a.T && t==a.T && s==stream);
    assert(v.grp_ptr==a.grp_ptr && v.grp_start==a.grp_start && v.grp_ent==a.grp_ent && v.n_groups==a.n_groups);
    assert(v.h==a.h && v.part==a.part && v.xq==sc.xq && v.xd==sc.xd && v.hq==sc.hq && v.hd==sc.hd);
}
namespace iq {
bool supported(int t) { return t==kIQ2_XS || t==kIQ2_XXS || t==kQ3_K || t==kIQ2_S; }
int block_values(int) { return 256; }
void gate_up(const Args& v,int g,int t,int s) { verify(v,g,t,s); assert(!v.plan_ptr); calls+='U'; }
void down(const Args& v,int g,int t,int s) { verify(v,g,t,s); assert(!v.plan_ptr); calls+='D'; }
#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
void direct(const Args& v,int s) {
    verify(v,10,2,s);
    assert(v.plan_ptr && v.plan_ptr==a.plan_ptr && v.tg==a.lay.K[0] && v.td==kQ3_K);
    assert(v.limit==a.limit && v.n_embd==5120 && v.n_ff==2304);
    for (int i=0;i<3;i++) assert(v.tr[i]==a.lay.trellis[i]);
}
void win17_gate(const Args& v,int s) { direct(v,s); calls+='u'; }
void win17_down(const Args& v,int s) { direct(v,s); calls+='d'; }
#endif
}
const char* type_name(int) { return "mock"; }
MxArgs mx_args(const x3::ExpertLayout&,int,int,float) { return {}; }
enum Kind { GateUpK, DownK };
template<Kind K> void launch_groups(const MxArgs& v,int width,int g,int t,int s) {
    assert(width==(K==GateUpK ? a.n_ff : a.n_embd));
    verify(v,g,t,s);
    calls+=K==GateUpK ? 'M' : 'N';
}
void wait_and_combine(const CombArgs& c,int t,HCPost* p,int s,const unsigned* w,unsigned val,int flags) {
    assert(t==a.T && s==stream && p==&post && !post.applied && flags==61);
    assert(w==a.wait_ptr && val==a.wait_val && c.k==a.k && c.n_embd==a.n_embd);
    assert(c.plan_ptr==a.plan_ptr && c.plan_w==a.plan_w && c.part==a.part);
    assert(c.cpu_part==a.cpu_part && c.cpu_flag==a.cpu_flag && c.sh_out==a.sh_out);
    assert(c.cpu_stride==(a.cpu_stride ? a.cpu_stride : size_t(a.n_embd)));
    assert(c.out==a.out && c.out_stride==a.out_stride);
    calls+='C';
}
void check(const char* label) { assert(!std::strcmp(label,"win_experts")); calls+='!'; }
"""

MAIN = r"""
enum Route { Direct, Group, MX, Invalid };
void run(Route route, bool pending=true, const RTQ17* ready=nullptr) {
    calls.clear();
    post.applied=true;
    bool ok=win_experts(a,stream,&post,pending ? &strata::dsv41k::glmf::pending : nullptr,ready);
    assert(!post.applied && ok==(route!=Invalid));
    std::string expected;
    if (route==Direct) expected="XuHdC!";
    if (route==Group || route==MX) {
        if (pending) expected+='G';
        expected+=route==MX ? "XMHNC!" : std::getenv("TEST_Q8K") ? "xUhDC!" : "XUHDC!";
    }
    if (ready && ready->x==a.x && a.x_stride==5120 && !std::getenv("TEST_Q8K") && route!=MX)
        expected.erase(expected.find('X'),1);
    assert(calls==expected);
}

int main() {
    unsigned long long plan[2]{};
    unsigned wait=0;
    float f[8]{};
    int i[4]{};
    a.grp_ptr=plan; a.plan_ptr=plan+1; a.grp_start=i; a.grp_ent=i+1; a.n_groups=i+2;
    a.x=f; a.h=f+1; a.part=f+2; a.plan_w=f+3; a.cpu_part=f+4; a.sh_out=f+5; a.out=f+6;
    a.wait_ptr=&wait; a.wait_val=24; a.cpu_flag=i+3; a.x_stride=5400; a.out_stride=5300;
    a.n_embd=5120; a.n_ff=2304; a.limit=7.0f; a.k=5; a.T=2;
    a.lay.trellis[1]=100; a.lay.trellis[2]=200;
    a.lay.K[0]=a.lay.K[1]=iq::kIQ2_XS; a.lay.K[2]=iq::kQ3_K;
    const Route target=std::getenv("TEST_DIRECT") ? Direct : Group;
#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
    // Test the inner guard independently of the caller's T and Q8K checks.
    iq::Args v{};
    v.tg=iq::kIQ2_XS; v.td=iq::kQ3_K; v.n_embd=5120; v.n_ff=2304;
    for (int rows=0;rows<=17;rows++)
        for (int picks=0;picks<=9;picks++)
            assert(iq::use_win17(v,rows,picks)==(rows==2 && picks==5 &&
                   (target==Direct || std::getenv("TEST_Q8K"))));
#endif
    run(target);
    RTQ17 handoff{a.x,stream,2,sc.xq,sc.xd,nullptr};
    run(target,true,&handoff); // stride mismatch
    a.x_stride=5120;
    run(target,true,&handoff);
    run(Group,false,&handoff);
    handoff.x=f+1;
    run(target,true,&handoff);
    a.x_stride=5400;
    run(Group,false);
    a.cpu_stride=5600;
    a.lay.K[0]=a.lay.K[1]=iq::kIQ2_XXS;
    run(target);
    for (device=-2;device<=5;device++) run(device==0 || device==1 ? target : Group);
    device=0;
    run(target);
    for (a.T=1;a.T<=16;++a.T)
        for (a.k=1;a.k<=8;++a.k) run(a.T==2 && a.k==5 ? target : Group);
    a.T=2; a.k=5;
    a.plan_ptr=nullptr; run(Group); a.plan_ptr=plan+1;
    a.n_embd=4864; run(Group); a.n_embd=5120;
    a.n_ff=2048; run(Group); a.n_ff=2304;
    a.lay.K[2]=iq::kIQ2_S; run(Group); a.lay.K[2]=iq::kQ3_K;
    a.lay.K[0]=a.lay.K[1]=iq::kIQ2_S; run(Group);
    a.lay.K[0]=a.lay.K[1]=a.lay.K[2]=0;
    run(MX); run(MX,false);
    available=false; run(Invalid); available=true;
    if (std::getenv("TEST_DIRECT")) {
        a.lay.K[0]=iq::kIQ2_XS; a.lay.K[1]=iq::kIQ2_XXS; a.lay.K[2]=iq::kQ3_K;
        run(Invalid);
        assert(g_errors==1);
    }
}
"""


@unittest.skipUnless(shutil.which(CXX), "requires a C++17 compiler")
class Win17DispatchTest(unittest.TestCase):
    def test_group_ownership(self):
        source = (SRC / "ds4_model.cu").read_text(encoding="utf-8")
        end = source.index('err = "exl3 win_experts failed"')
        start = source.rindex("gf::MoeWin ", 0, end)
        caller = " ".join(source[start:end].split())
        self.assertEqual(caller.count("moe_win_group("), 1)
        self.assertIn("if (lay.fmt != gg::kFmtMXFP4) gf::moe_win_group(mw, s);", caller)
        self.assertRegex(caller, r"lay.fmt == gg::kFmtMXFP4 \? gg::win_experts\(wa, s, [^;]*, &mw, rtq17\.x \? &rtq17 : nullptr\)"
                                 r" : x3::win_experts\(wa, s\)")

    def test_routes(self):
        flags = ["-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror"]
        if os.environ.get("UBSAN") == "1":
            flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
        baseline = dict(DS4_MI50_WIN17="1", DS4_MI50_IQ17="1", DS4_MI50_EXPERT13="1",
                        DS4_MI50_IQ="3", DS4_MI50_DECODE="3")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("DS4_", "TEST_"))}
        with tempfile.TemporaryDirectory(prefix="strata-win17-dispatch-") as tmp:
            binary = Path(tmp) / "probe"
            source = probe()
            for defs in ([], ["-DSTRATA_USE_HIP"], ["-DSTRATA_USE_HIP", "-DSTRATA_EXPERIMENTAL_GFX906"]):
                subprocess.run([CXX, *flags, *defs, "-x", "c++", "-", "-o", str(binary)],
                               input=source, text=True, check=True)
                fast = len(defs) == 2
                profiles = [(baseline, fast), (dict(baseline, DS4_IQ_Q8K="1", TEST_Q8K="1"), False)]
                if fast:
                    for key in baseline:
                        for value in (None, "", "0", "1x", "2", "1" if baseline[key] == "3" else "01"):
                            settings = baseline.copy()
                            if value is None:
                                del settings[key]
                            else:
                                settings[key] = value
                            profiles.append((settings, False))
                    for cap in ("0", "1", "2", "4"):
                        profiles.append((dict(baseline, DS4_WIN_NE=cap), cap != "1"))
                for settings, direct in profiles:
                    with self.subTest(defs=defs, settings=settings):
                        child = dict(env, **settings)
                        if direct:
                            child["TEST_DIRECT"] = "1"
                        result = subprocess.run([str(binary)], cwd=tmp, env=child, timeout=10,
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
