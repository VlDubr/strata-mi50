#!/usr/bin/env python3
"""Cgroup CPU use during cold prefill, decode and cache replay.

python3 -B cpu.py p17e p17f
python3 -B cpu.py --pack --root /path/to/records p17e

The sampler takes a snapshot about every two seconds and records the last
line number reached by the benchmark driver. Use only samples strictly
inside each scenario. Edge intervals are excluded. This is a coarse
utilization estimate, separate from the event timers in the model.
"""
import argparse
import json
from pathlib import Path
import re
from statistics import mean

HERE = Path(__file__).parent
KEYS = ('ts', 'usage_usec', 'user_usec', 'system_usec', 'throttled_usec',
        'rbytes', 'wbytes', 'pgmajfault', 'pgscan', 'MemAvailable', 'swap')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pack(root, tag):
    spans = json.loads((root / (tag + '-spans.json')).read_text())
    rows = [json.loads(x) for x in (root / (tag + '-io.jsonl')).read_text().splitlines()]
    result = {}
    for key, (start, end) in spans.items():
        require(key.startswith(tag) and 0 < start < end, 'invalid log markers')
        part = [[*[x[k] for k in KEYS], *x['busy']] for x in rows if start <= x['line'] < end]
        if len(part) >= 3:
            summarize(part)
            result[key[len(tag):].lstrip('-') or 'decode'] = part
    require(result, 'no complete intervals')
    path = HERE / (tag + '-cpu.json')
    path.write_text('{\n' + ',\n'.join(
        json.dumps(k) + ':[\n' + ',\n'.join(json.dumps(a, separators=(',', ':')) for a in v) + '\n]'
        for k, v in result.items()) + '\n}\n', encoding='utf-8')


def summarize(rows):
    require(len(rows) >= 3, 'short interval')
    for row in rows:
        require(len(row) == len(KEYS) + 4 and type(row[0]) in (float, int)
                and all(type(v) is int and v >= 0 for v in row[1:])
                and all(v <= 100 for v in row[-4:]), 'invalid sample')
    for a, b in zip(rows, rows[1:]):
        require(0 < b[0]-a[0] <= 5, 'time gap')
        require(all(b[k] >= a[k] for k in range(1, 9)), 'counter discontinuity')
    def delta(k):
        return rows[-1][k] - rows[0][k]
    secs = delta(0)
    return dict(seconds=round(secs, 2),
                cpu_seconds=round(delta(1)/1e6, 3),
                cores=round(delta(1)/1e6/secs, 3),
                user_cores=round(delta(2)/1e6/secs, 3),
                sys_cores=round(delta(3)/1e6/secs, 3),
                throttled_us=delta(4), read_B=delta(5), write_B=delta(6),
                major_faults=delta(7), scanned_pages=delta(8),
                available_min_B=min(x[9] for x in rows), swap_max_B=max(x[10] for x in rows),
                busy_pct=[round(mean(x[j] for x in rows), 1) for j in range(-4, 0)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=HERE)
    parser.add_argument('--pack', action='store_true', help='Reduce raw records to the published per-test arrays')
    parser.add_argument('tags', nargs='+')
    args = parser.parse_args()
    for tag in args.tags:
        require(re.fullmatch('p17[a-z0-9]+', tag), 'invalid tag')
        if args.pack:
            pack(args.root, tag)
        path = (HERE if args.pack else args.root) / (tag+'-cpu.json')
        data = json.loads(path.read_text())
        require('decode' in data, 'missing initial run')
        for k, v in data.items():
            print(json.dumps(dict(tag=tag, case=k, **summarize(v)), allow_nan=False))


if __name__ == '__main__':
    main()
