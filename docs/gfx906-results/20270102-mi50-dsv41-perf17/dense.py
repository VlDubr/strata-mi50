#!/usr/bin/env python3
"""Check dispatch choices for DENSE17=3 and their measured margins.
python3 -B dense.py [directory containing p17-fat17*.log]
"""
from pathlib import Path
from statistics import median
import sys

ROOT = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
MAIN, LAST = (3049,3047,2979,3035), (3014,3045,2977,3010)
LENS = MAIN+LAST
TAIL = tuple(t%768 for t in LENS)
A, K = -605559663, -605559679

def need(ok, what):
    if not ok:
        raise ValueError(what)

def read(kind, gpu):
    lines = (ROOT/f"p17-fat17{kind}-{gpu}.log").read_text().splitlines()
    need(lines[-1].startswith("done elapsed_s=") and sum(x.startswith("done ") for x in lines)==1,"truncated or duplicate run")
    records=[]
    for line in lines:
        words=line.split()
        if not words: continue
        tag=words[0]
        if tag.startswith("shape="): tag="dims"
        else: words=words[1:]
        data=dict(w.split("=",1) for w in words)
        need(len(data)==len(words) and tag not in ("guard","FAIL","blas_error"),line)
        records.append((tag,data))
    def rows(tag,**match):
        return [r for t,r in records if t==tag and all(r.get(k)==str(v) for k,v in match.items())]
    hdr,=rows("fat17"+kind,gpu=gpu,arch="gfx906",hipblas="3.6.0",rocblas="5.6.0.8d1ae90eff7")
    seed=int(hdr["seed"])
    need(seed>0 and lines[0].startswith(("split ","fat17")),"bad header")
    if kind.startswith("ep"):
        need([hdr[k] for k in ("m","k","lda","ldb","ldc","tiles")]==["1280","6144","6144","6144","25600","20"],"Engram layout")
    if kind=="ext":
        need(hdr["mode"]=="all" and len(rows("parity"))==16,"ext coverage")
    elif kind=="next":
        need(hdr["mode"]=="q" and len(rows("parity"))==16,"query coverage")
    else:
        want=(256,512) if kind=="ep2" else TAIL[:4] if gpu%2==0 else TAIL[4:]
        need([int(r["ns"]) for r in rows("case")]==list(want) and len(rows("parity"))==2*len(want),"slab coverage")
    return seed,rows

def check(kind,gpu,shape,n,mode,idx):
    seed,rows=logs[kind,gpu]
    if kind=="ext":
        m=1280 if shape=="wq_a" else 512
        dims,=rows("dims",shape=shape,m=m,n=n,k=5120,lda=5120,ldb=5120,ldc=m,tested=3)
        key=dict(shape=shape,T=n)
        parity,=rows("parity",**key)
        need(parity["guards"]=="0" and parity["ranges"]=="3" and parity["screened"]==parity["finalists_exact"]=="3","ext parity")
        need(len(rows("trial",**key))==3 and not rows("reject",**key),"ext trials")
        key.update(id=idx)
    else:
        if kind=="next":
            key=dict(shape=shape,n=n)
            parity=rows("parity",**key)
            need(all(r["tiles"]=="5" and r["tested"]==r["exact"] for r in parity),"WQB tiles")
            need(not rows("reject",**key,id=idx),"rejected query")
        else:
            key=dict(ns=n)
            parity=rows("parity",active=n*25600)
            need(not rows("mismatch",ns=n,mode=mode),"rejected Engram")
            if kind=="ep3":
                seed+=n
                need(all(int(r["tail"])==(768-n)*25600 and int(r["ns"])==n for r in parity),"tail length")
                bad={r["mode"] for r in rows("mismatch",ns=n)}
                need(bad==({"fused_ns","pad768"} if n in (673,675) else set()),"unexpected tail mismatch")
        count=len(rows("trial",**key))
        need(len(parity)==2 and [int(r["seed"]) for r in parity]==[seed,seed^0x9e3779b9],"missing seed")
        need(all(r["guards"]=="0" and int(r["exact"])==count for r in parity),"guard or trial count")
        if mode: key.update(mode=mode,group=512 if mode=="split512" else n)
        if kind!="ep3": key.update(id=idx)
    r,=rows("trial",**key)
    t,u,p,a,b,lo=[float(r[k]) for k in "hip_ms sol_ms median_pct abba_pct baab_pct min_pct".split()]
    need(r["status"]=="exact" and 0<u<t<10000 and 0<lo<=min(a,b,p) and max(a,b,p)<100 and p>=3, f"not a win: {key}")
    return seed,p,lo,t-u

def report(kind,gpus,shape,lengths,mode="",idx=0):
    data=[]
    for n in lengths:
        pair=[check(kind,g,shape,n,mode,idx) for g in gpus]
        need(pair[0][0]!=pair[1][0],"same seed")
        data.extend(pair)
    gains=[d[1] for d in data]
    print(f"{shape:6} {mode or 'id':13} {idx:10} gpu={gpus} n={','.join(map(str,lengths))} "
          f"worst={min(d[2] for d in data):.2f}% median={median(gains):.2f}% "
          f"median_ms_saved={median(d[3] for d in data):.3f}")

if __name__=="__main__":
    try:
        logs={(k,g):read(k,g) for k,gs in (("ext",(0,2)),("next",(1,3)),("ep2",(1,3)),("ep3",range(4))) for g in gs}
        report("ext",(0,2),"wq_a",LENS,idx=A)
        report("ext",(0,2),"wkv",LENS,idx=K)
        report("next",(1,3),"wq_b",TAIL,idx=A)
        report("ep2",(1,3),"eg",(256,),"group_id",K)
        report("ep2",(1,3),"eg",(512,),"fused_default")
        for gs,tails in [((0,2),TAIL[:4]),((1,3),TAIL[4:])]:
            report("ep3",gs,"eg",[t for t in tails if t not in (673,675)],"fused_ns")
            report("ep3",gs,"eg",[t for t in tails if t in (673,675)],"split512")
        print("PASS 34 shapes on two GPUs each. WQB times cover 5 tiles, Engram 20. No end-to-end timing.")
    except (ValueError, KeyError, OSError, IndexError) as e:
        sys.exit(f"FAIL {e}")
