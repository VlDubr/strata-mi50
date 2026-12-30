#!/usr/bin/env python3
"""Limit regression on the old traffic mix without using benchmark routing data."""
from calibrate import BUDGET, COUNTERS, PACK, Path, read, diff, norm, mix, misses, statistics


def main():
    types = [line.split() for line in Path('types.txt').read_text().splitlines()]
    sizes = [2 * int(r[2]) + int(r[4]) for r in types]
    live = norm(read('profile-v1.bin'))
    prior = norm(read(PACK / 'profile-1214.bin', extra=True))
    snaps = [read('profile-beforetrain.bin')] + [read(f'profile-train{i}.bin') for i in range(4)]
    train = diff(snaps[-1], snaps[0])
    folds = [diff(b, a) for a, b in zip(snaps, snaps[1:])]
    pairs = [(mix(prior, norm(diff(train, f)), .1), norm(f)) for f in folds]
    fresh = mix(prior, norm(train), .1)
    scores = []
    for i in range(21):
        weight = i / 20
        recent = statistics.mean(misses(mix(live, p, weight), v, sizes) for p, v in pairs)
        old = misses(mix(live, fresh, weight), live, sizes)
        scores.append((max(recent, old), weight))
        print(f'historical weight {weight:.2f} cross-validation {recent:.3f} historical {old:.3f}')
    worst, weight = min(scores)
    print(f'Minimax expected CPU picks/200: {worst:.3f}, historical weight {weight:.2f}')
    with open('profile-balanced.bin', 'xb') as f:
        f.write(COUNTERS.pack(*(round(x * 1000000) for x in mix(live, fresh, weight))))


if __name__ == '__main__':
    main()
