#!/usr/bin/env python3
"""Screen contiguous partitions using rounded budgets. No benchmark queries enter this calculation."""
import itertools
from functools import lru_cache
from calibrate import read, norm, BUDGET, E, Path

t = [s.split() for s in Path('types.txt').read_text().splitlines()]
size = [int(x[2])*2+int(x[4]) for x in t]
p = norm(read('profile-balanced.bin'))
rates = {'IQ2_XXS': .314, 'IQ2_XS': .334, 'IQ2_S': .337}


@lru_cache(None)
def group(g, a, b):
    room = BUDGET[g] - (b-a-10)*250000000
    cold = [0.]*(b-a)
    dma = 0.
    for k in sorted(range(a*E, b*E), key=lambda k: -p[k]/size[k//E]):
        l = k//E
        if room >= size[l]:
            room -= size[l]
        else:
            cold[l-a] += p[k]
            dma += size[l]*(1-(1-p[k])**(5*681))
    cpu = sum(5*x*rates[t[l][1]] for l,x in enumerate(cold,a))
    return (5*sum(cold), cpu, dma/1e9)


def screen(split):
    bounds = list(itertools.accumulate(split, initial=0))
    stats = [group(i,a,b) for i,(a,b) in enumerate(zip(bounds,bounds[1:]))]
    picks, cpu, dma = zip(*stats)
    return sum(cpu), sum(picks), max(dma), split, picks


if __name__ == '__main__':
    rows = sorted(screen(s) for s in itertools.product(range(8,13),repeat=4) if sum(s)==40)
    for cpu, misses, dma, split, groups in rows[:8]:
        print(split, 'expected CPU ms %.3f, CPU picks %.2f, peak DMA %.2f GB, picks per GPU'%(
            cpu, misses, dma), [round(x,2) for x in groups])
