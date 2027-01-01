#!/usr/bin/env python3
"""Emit a gfx906 A/B probe of the single-key and paired prefill indexers."""
import argparse
from pathlib import Path

if __package__:
    from . import mi50_index15 as base
else:
    import mi50_index15 as base


SINGLE = r"""
// Launch the single-key specialization directly. This leaves the six
// optional on-device reference checks for the production dispatcher.
void single_key(Data* d, Job job) {
    auto [T,n,stride,lim,blk,multi,nullrow]=job;
    KvPtrs ptrs{};
    if(multi)for(int t=0;t<T;t++)ptrs.ptr[t]=nullrow&&t==1?nullptr:d->keys+t*80;
    const int* cd=blk>1?d->cand:nullptr;
    float* out=d->scores+Pad;
    const dim3 grid((n+255)/256,T);
    if(multi)mi50_index15::score_tile<true><<<grid,256>>>(
        d->q,d->w,nullptr,ptrs,n,cd,CS,blk,lim,out,stride,nullptr,nullptr);
    else mi50_index15::score_tile<false><<<grid,256>>>(
        d->q,d->w,d->keys,ptrs,n,cd,CS,blk,lim,out,stride,nullptr,nullptr);
}
"""


BOUNDARIES = r"""
    // A block handles two groups of 256 keys. Exercise the exact end of
    // either group, partial groups, and rows that end before the last tile.
    for(int n:{16384,16385,16639,16640,16641,16895,16896,16897}) {
        for(int R:{1,2}) {
            Job j{8,n,n+7,{},1,false,false};
            j.r.gen=1;j.r.p0=n*R-j.T;j.r.R=R;j.r.kcap=512;
            if(!compare(j,true,false))return 12;
        }
    }
    for(int p:{256,511,512,513,15361,16277,16384}) {
        Job j{8,16384,16387,{},8,false,false};
        j.r.gen=2;j.r.p0=p-j.T;j.r.R=1;j.r.blk=8;j.r.ccap=CS;
        if(!compare(j,true,false))return 13;
    }
    // All guard and boundary cases used the independent perf14 reference.
    // Time only the single-key and paired production paths.
    score.erase(score.begin());
"""


def source():
    src = base.source()
    replacements = [
        ("void score15(Data*", SINGLE + "\nvoid score15(Data*"),
        ('{"index15",score15,{}}', '{"index15",single_key,{}},{"index16",score15,{}}'),
        ("    OK(hipSetDevice(id));",
         '    if(setenv("DS4_MI50_INDEX16","1",1))return 1;\n    OK(hipSetDevice(id));'),
        # Run the existing spectrum of outliers on generated prefill rows,
        # activating both the paired kernel and its per-key FP32 fallback.
        ("Job j{2,1733,1736,{},1,true,false};",
         "Job j{4,16385,16388,{},1,false,false};j.r.gen=1;j.r.p0=j.n-j.T;j.r.R=1;"),
        ("    for(int T:{1,2,32,64,128,256,768}){", BOUNDARIES + "    for(int T:{32,64,128,256,768}){"),
        ("if(!compare(j,true,true)||!compare(j,false,true))return 2;", "if(!compare(j,true,true))return 2;"),
        ("if(!compare(j,false,true))return 4;", "if(!compare(j,false,false))return 4;"),
    ]
    for old, new in replacements:
        if src.count(old) != 1:
            raise ValueError(f"Unexpected perf15 harness near {old!r}")
        src = src.replace(old, new)
    return src


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", required=True, type=Path)
    parser.parse_args().emit.write_text(source(), encoding="utf-8")
