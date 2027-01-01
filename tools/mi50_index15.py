#!/usr/bin/env python3
"""Emit a gfx906 A/B probe of the production perf14b and perf15 indexers."""
import argparse
from pathlib import Path

if __package__:
    from . import mi50_index14 as base
else:
    import mi50_index14 as base


def source():
    kernels = (base.SRC / "ds4_kernels.cu").read_text(encoding="utf-8")
    index = (base.SRC / "ds4_index15.inc").read_text(encoding="utf-8")
    dispatch = "template<bool Multi>\nstatic void mi50_score14("
    start = kernels.index("template<bool Multi>\nstatic void mi50_score15(")
    host = kernels[start:kernels.index(dispatch, start)]
    # Share perf14b's guard checks, output pitches, ordered comparisons and
    # timing rotation. In this standalone process only, switch dispatch at
    # run time to measure both paths in the same binary.
    src = base.source().split("    for(int T:{1,2,64}){", 1)[0]
    changes = [
        ("bool mi50_index15_enabled() {return false;}",
         "#include <atomic>\nbool use15;\nbool mi50_index15_enabled() {return use15;}"),
        (dispatch, index + "\n" + host + dispatch),
        ("Tokens=128", "Tokens=768"),
        ("MaxScores=2*1024*1024", "MaxScores=16*1024*1024"),
        ("sizeof(Data)<100", "sizeof(Data)<130"),
        ("struct Trial {", TRIALS + "\nstruct Trial {"),
        ('{"ref",run_score<false>,{}},{"index14",run_score<true>,{}}',
         '{"index14",run_score<true>,{}},{"index15",score15,{}}'),
        ('{"ref",run_pick<0>,{}},{"index14",run_pick<1>,{}},{"long",run_pick<2>,{}}',
         '{"index14b",select_rows<false>,{}},{"index15",select_rows<true>,{}}'),
        ("bool check=c.f==run_pick<2>;", "bool check=!is_score && !job.r.gen;"),
        ("const int repeats=(is_score&&(T*n>=64000))?2:(is_score||n>16384)?8:24;",
         "const int repeats=T*n>=64000?1:8;"),
    ]
    for old, new in changes:
        if src.count(old) != 1:
            raise ValueError(f"Unexpected perf14 harness near {old!r}")
        src = src.replace(old, new)
    return src + CASES


TRIALS = r"""
void score15(Data* d, Job job) {
    auto [T,n,stride,lim,blk,multi,nullrow]=job;
    KvPtrs ptrs{};
    if(multi)for(int t=0;t<T;t++)ptrs.ptr[t]=nullrow&&t==1?nullptr:d->keys+t*80;
    const int* cd=blk>1?d->cand:nullptr;
    float* out=d->scores+Pad;
    if(multi) mi50_score15<true>(d->q,d->w,nullptr,ptrs,T,n,cd,CS,blk,lim,out,stride,nullptr);
    else mi50_score15<false>(d->q,d->w,d->keys,ptrs,T,n,cd,CS,blk,lim,out,stride,nullptr);
}
template<bool Use15>
void select_rows(Data* d,Job j) {
    use15=Use15;
    run_pick<2>(d,j);
}
"""

CASES = r"""
    // Q and K are E2M1 with power-of-two scales per 32 values.
    const int levels[16]={0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
    for(int i=0;i<Tokens*K*D;i+=32) {
        float sc=std::ldexp(1.f,int(rng()%4)-2);
        for(int j=0;j<32;j++)h->q[i+j]=levels[rng()%16]*sc;
    }
    for(int i=0;i<Cap+23;i++){
        auto* key=h->keys+80*i;
        for(int j=64;j<68;j++)key[j]=i%29==0?0:120+(rng()%5);
    }
    OK(hipMemcpy(d,h,sizeof(Data),hipMemcpyHostToDevice));

    // Deliberately trigger the exact F32 fallback, including one outlier
    // inside an otherwise eligible wave and both sides of the span limit.
    for(int shape=0;shape<10;shape++) {
        Job j{2,1733,1736,{},1,true,false};
        j.r.n[0]=1733;j.r.n[1]=1300;j.r.k[0]=512;j.r.k[1]=210;
        std::vector<float> q(h->q,h->q+8192);
        std::vector<uint8_t> keys(h->keys,h->keys+80*1800);
        if(shape==0)for(float& x:q)x=val();
        if(shape==1){q[31]=std::ldexp(1.0f,-66);q[4096+2]=0.1f;}
        if(shape==2)for(int i=0;i<1800;i++)keys[80*i+64]=(i%127==1?192:103);
        if(shape==3)for(int i=0;i<4096;i++)q[i]=i%2?0.0f:-0.0f;
        if(shape==4)for(int i=0;i<1800;i++)keys[i*80+65]=i%9==0?0:130;
        if(shape==5||shape==6) {
            for(int i=0;i<8192;i++)q[i]=std::ldexp(float(15-(i%31)),i%128<32?1:shape==5?-8:-9);
            for(int i=0;i<1800;i++)std::memset(&keys[i*80+64],127,4);
        }
        if(shape==7){q[0]=INFINITY;q[4096]=NAN;}
        if(shape==8){keys[64]=255;keys[80+65]=1;keys[160+66]=164;}
        if(shape==9){q[1]=std::ldexp(1.f,-149);q[4097]=std::ldexp(1.f,100);}
        OK(hipMemcpy(d->q,q.data(),q.size()*4,hipMemcpyHostToDevice));
        OK(hipMemcpy(d->keys,keys.data(),keys.size(),hipMemcpyHostToDevice));
        if(!compare(j,true,false))return 8;
    }
    OK(hipMemcpy(d,h,sizeof(Data),hipMemcpyHostToDevice));
    // Cover both compression ratios plus the shortlisted rows in both
    // phases. Explicit decode sizes retain R even when gen is zero.
    for(bool prefill:{false,true})for(int kind:{0,1,2}) {
        int R=kind==0?2:1, n=kind==2?16384:131072/R;
        Job j{prefill?4:2,n,n+3,{},kind==2?8:1,!prefill,false};
        j.r.R=R;
        if(prefill){
            j.r.gen=kind==2?2:1;j.r.p0=131072-j.T;j.r.blk=j.blk;j.r.ccap=CS;j.r.kcap=512;
        }else{
            for(int t=0;t<j.T;t++){
                j.r.n[t]=t?101:131072/R;j.r.k[t]=t?101:kind==2?CS:512;
            }
            if(kind==2){j.r.use_cand_mask=1;j.r.cand_mask=1;}
        }
        if(!compare(j,true,false))return 10;
    }
    const char* check=getenv("DS4_MI50_INDEX15_CHECK");
    if(check&&!strcmp(check,"1")&&mi50_index15::sampled.load()!=63u)return 11;
    for(int T:{1,2,32,64,128,256,768}){
        for(int n:{16384,32769,65536,131072,131073,262144}){
            if(T*(n+3)>MaxScores)continue;
            if((T==2||T==128) && n!=16384&&n!=131072)continue;
            if(T==256&&n!=65536)continue;
            Job j{T,n,n+3,{},1,T==2,false};
            if(T>2){j.r.gen=1;j.r.p0=2*n-T;j.r.R=2;j.r.kcap=512;}
            else for(int t=0;t<T;t++){j.r.n[t]=n-7*t;j.r.k[t]=std::min(n-7*t,512);}
            if(!compare(j,true,true)||!compare(j,false,true))return 2;
            if(n==16384){
                j.blk=8;
                if(T>2){j.r.gen=2;j.r.blk=8;j.r.ccap=CS;j.r.p0=105100;j.r.R=1;}
                else for(int t=0;t<T;t++){j.r.n[t]=17197-17000*t;j.r.k[t]=CS-2000*t;}
                if(T==2){j.r.use_cand_mask=1;j.r.cand_mask=1;}
                if(!compare(j,true,true))return 3;
                if(T>2)j.r.gen=3;
                else for(int t=0;t<T;t++){j.r.n[t]=t?197:n;j.r.k[t]=t?197:512;}
                if(!compare(j,false,true))return 4;
                if(T==2){j.nullrow=true;if(!compare(j,true,false))return 5;}
            }
        }
    }

    // The final lists, including ties and non-finite ordinals, must agree
    // bitwise after partitioning as well as in the direct prefill selector.
    for(int mode=0;mode<4;mode++){
        for(int i=0;i<2*262160;i++){
            if(!mode)h->scores[i]=0.f;
            else if(mode==1)h->scores[i]=float(i%7)-3.f;
            else if(mode==2)h->scores[i]=i%2?-INFINITY:INFINITY;
            else{uint32_t u=rng();std::memcpy(&h->scores[i],&u,4);}
        }
        OK(hipMemcpy(d->scores,h->scores,2*262160*4,hipMemcpyHostToDevice));
        for(int n:{16384,16385,32769,65537,131073,262144}){
            Job j{2,n,n+3,{},1,true,false};
            j.r.n[0]=n;j.r.k[0]=512;j.r.n[1]=1300;j.r.k[1]=511;
            if(!compare(j,false,false))return 6;
        }
        Job j{8,32768,32771,{},1,false,false};
        j.r.gen=1;j.r.p0=j.n-j.T;j.r.R=1;j.r.kcap=512;
        if(!compare(j,false,false))return 7;
    }
    if(!split||mi50_index15::rejected.load())return 9;
    printf("guarded score=%d pick=%d split=%d\n",scored,picked,split);
    OK(hipEventDestroy(a));OK(hipEventDestroy(b));OK(hipFree(d));delete h;
}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", required=True, type=Path)
    parser.parse_args().emit.write_text(source(), encoding="utf-8")
