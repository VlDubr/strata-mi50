"""Estimate the critical stage under all 85 contiguous MI50 layer partitions on J."""
import itertools
from pathlib import Path
import re
import sys
sys.dont_write_bytecode = True
root = Path(__file__).resolve().parent
import pipeline
import tiles

lines=(root/'p17j-counters.log').read_text(encoding='utf-8').splitlines()
runs=tiles.analyze(lines)
def check(ok,why):
    if not ok:
        raise ValueError(why)
check([r[0] for r in runs]==[131072,131072,65536,196608,262040],"unexpected run identities")
batches=[]
current=[]
active=False
for line in lines:
    if line.startswith('ds4 stage17 '):
        active=True
    if line.startswith('ds4 batch transfers, CUDA'):
        m=re.match(r'ds4 batch transfers, CUDA(\d+): requests (\d+), H2D (\d+) bytes',line)
        check(m and int(m[1])==len(current),"transfer order")
        current.append((int(m[2]),int(m[3])))
        if len(current)==4:
            if active:
                check(all(n==1 for n,_ in current),"ambiguous transfer batch")
                batches.append([b for _,b in current])
            active=False
            current=[]
check(len(batches)==len(runs) and not current and not active,"incomplete transfer history")
base=(10,)*4
splits=[s for s in itertools.product(range(8,13),repeat=4) if sum(s)==40]
check(len(splits)==85,"split count")
def costs(w,s):
    cuts=list(itertools.accumulate(s,initial=0))
    return [sum(w[a:b]) for a,b in zip(cuts,cuts[1:])]
def fmt(rr):
    return ' '.join(f'{v:.3f}' for v in rr)
def label(s):
    return ','.join(map(str,s))
ready=[pipeline.fields(l) for l in lines if l.startswith("ds4 mem17 phase=ready ")]
floors=[tuple(map(int,m.groups())) for l in lines if (m:=re.search(r'CUDA(\d+) compact16: .* (\d+) free \(floor (\d+)\)',l))]
check([r['gpu'] for r in ready]==[0,1,2,3] and [i for i,*_ in floors]==[0,1,2,3],"memory coverage")
if sys.argv[1:] not in ([], ["--layers"]):
    raise SystemExit("usage: python3 split17.py [--layers]")
print("GPU resident cpu experts_GB ready_free_MiB compact_spare_MiB")
for r,(g,free,floor) in zip(ready,floors):
    check(r['layers']==10 and r['resident']+r['cpu']==3840,"expert count")
    print(g,r['resident'],r['cpu'],round(r['experts']/1e9,3),r['free']/2**20,(free-floor)/2**20)
scores={s:[] for s in splits}
for j,((total,chunks,step,last,cards),payload) in enumerate(zip(runs,batches)):
    if total==65536:
        continue
    layers={i:r for g,c in enumerate(cards) for i,r in c['layers'].items()}
    check(set(layers)==set(range(40)) and all(set(c['layers'])==set(range(10*g,10*g+10)) for g,c in enumerate(cards)),"layer coverage")
    work=[]
    for i in range(40):
        r=layers[i]
        check(r['n']==chunks-2 and all(r[k]>=0 for k in pipeline.STAGES),"bad layer")
        work.append(sum(round(r[k]*100) for k in pipeline.STAGES)/100000)
    initial=costs(work,base)
    if not j:
        ref=pipeline.analyze(lines,'p17j')
        check(all(abs(c['event_sum_ms']/1000-v)<1e-6 for c,v in zip(ref['cards'],initial)),"pipeline mismatch")
    peak=max(initial)
    for s in splits:
        scores[s].append(100*(1-max(costs(work,s))/peak))
    rank=sorted(splits,key=lambda s:max(costs(work,s)))
    print(f'\n#{j+1} {total} tokens, {chunks-2} x {step} interior, tail {last}')
    print('GPU s   ',fmt(initial))
    for k in ('middle_ms','handoff_ms'):
        print(k,fmt(c['stage17'][k]/1000 for c in cards))
    print('H2D GB  ',fmt(v/1e9 for v in payload))
    print('best 3',[(label(s),round(scores[s][-1],4),fmt(costs(work,s))) for s in rank[:3]])
    print('fractional floor s',round(sum(work)/4,3),'gain %',round(100*(1-sum(work)/4/peak),3))
    print('boundary L9,10,19,20,29,30 s',fmt(work[i] for i in (9,10,19,20,29,30)))
    print('G1 shared s',fmt(layers[i]['shared']/1000 for i in range(10,20)))
    # Unlimited fractional relocation from G1 to G3, leaving G0/G2 fixed.
    cap=peak-max(initial[0],initial[2],(initial[1]+initial[3])/2)
    eg=sum(cards[1]['egcost17'][k] for k in tiles.TIMES)/1000
    print('G1->G3 max s, L14 Engram interval s, shared L19 cap s',fmt([cap,eg,min(cap,layers[19]['shared']/1000)]))
    print('L19 x16 + acc GB',round(step*(chunks-2)*5120*6/1e9,3))
    if not j:
        print('bounds wall s through call 384',fmt(c['bounds']['wall_ms']/1000 for c in ref['cards']))
    check(rank[0]==base and scores[rank[1]][-1]<0,"changed J optimum")
    check(all(max(p)==peak for p in itertools.permutations(initial)),"permutation invariant")
    if '--layers' in sys.argv:
        print('layer s',fmt(work))
print('\nmaximin, gains %, strict improvements',sum(min(v)>0 for v in scores.values()))
for s in sorted(scores,key=lambda s:min(scores[s]),reverse=True)[:5]:
    print(label(s),fmt(scores[s]))
