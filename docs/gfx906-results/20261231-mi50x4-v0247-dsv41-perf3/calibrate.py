#!/usr/bin/env python3
"""Calibrate DSV4.1-1214 counters without using any benchmark completions as training data."""
from pathlib import Path
import struct
import statistics

LAYERS, E = 40, 384
COUNTERS = struct.Struct('<%dI' % (LAYERS * E))
BUDGET = [30330000000, 30450000000, 30530000000, 30070000000]
WIDTH = 10
PACK = Path.home() / 'strata-data/packs/dsv41-1214-uncensored-iq2_xs'


def read(name, extra=False):
    buf = Path(name).read_bytes()
    if len(buf) != COUNTERS.size and not (extra and len(buf) == 43 * E * 4):
        raise ValueError(f'Unexpected counter shape in {name}')
    return COUNTERS.unpack_from(buf)


def diff(a, b):
    d = [x - y for x, y in zip(a, b)]
    sums = {sum(d[i:i+E]) for i in range(0, len(d), E)}
    if min(d) < 0 or len(sums) != 1 or min(sums) <= 0 or min(sums) % 5:
        raise ValueError('Missing snapshot, rollover or incomplete routing counters')
    return d


def norm(c):
    out = []
    for i in range(0, len(c), E):
        row = c[i:i+E]
        scale = 1.0 / sum(row)
        out.extend(x * scale for x in row)
    return out


def mix(prior, new, weight):
    return [p * weight + n * (1 - weight) for p, n in zip(prior, new)]


def misses(profile, test, sizes):
    # Reproduce hits/byte with rounded group budgets. The small per-layer floors
    # are inactive for this workload. This estimate does not time the CPU lane.
    total = 0
    for g, room in enumerate(BUDGET):
        lo = g * WIDTH * E
        offers = sorted(range(lo, lo + WIDTH * E), key=lambda k: -profile[k] / sizes[k // E])
        for k in offers:
            size = sizes[k // E]
            if room >= size:
                room -= size
            else:
                total += test[k]
    return 5 * total


def main():
    types = [line.split() for line in Path('types.txt').read_text().splitlines()]
    assert [int(r[0]) for r in types] == list(range(LAYERS))
    sizes = [2 * int(r[2]) + int(r[4]) for r in types]
    raw = read('profile-v1.bin')
    priors = {'live': norm(raw), '1214': norm(read(PACK / 'profile-1214.bin', extra=True))}
    snaps = [read('profile-beforetrain.bin')] + [read(f'profile-train{i}.bin') for i in range(4)]
    folds = [diff(b, a) for a, b in zip(snaps, snaps[1:])]
    print('Calibration tokens per fold:', [sum(f[:E]) // 5 for f in folds])
    train = diff(snaps[-1], snaps[0])
    pairs = [(norm(diff(train, f)), norm(f)) for f in folds]
    scores = []
    for key, prior in priors.items():
        for w in [0, .025, .05, .1, .2, .35, .5, .65, .8, .9, 1]:
            rates = [misses(mix(prior, t, w), v, sizes) for t, v in pairs]
            avg = statistics.mean(rates)
            print('%-5s %.3f => %.3f' % (key, w, avg), ' '.join('%.2f' % r for r in rates))
            scores.append((avg, key, w))
    avg, key, w = min(scores)
    chosen = mix(priors[key], norm(train), w)
    print('Best held-out mean CPU picks/200: %.3f with %s prior weight %.3f' % (avg, key, w))
    # Evaluate only after selecting the profile. Never use these counts in the mixture.
    check = norm(diff(snaps[0], raw))
    for k, p in [('live', priors['live']), ('calibrated', chosen)]:
        print('%s: estimated CPU picks/200 on separate measurements %.3f, on historic counters %.3f' %
              (k, misses(p, check, sizes), misses(p, priors['live'], sizes)))
    with open('profile-cal.bin', 'xb') as f:
        f.write(COUNTERS.pack(*(round(x * 1000000) for x in chosen)))


if __name__ == '__main__':
    main()
