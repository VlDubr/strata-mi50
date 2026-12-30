#!/usr/bin/env python3
"""Repeat the N=4 transition with the same two warm and two fresh prompts."""
import json
from pathlib import Path
import subprocess
import sys


def group(script, n, tokens):
    line = subprocess.check_output([sys.executable, script + '.py', '--levels', str(n),
                                    '--tokens', str(tokens), '--repeat', '1'], timeout=130)
    t = json.loads(line)
    assert t['n'] == n and t['total'] == n * tokens
    return line


if __name__ == '__main__':
    with Path('transition.jsonl').open('xb') as f:
        for iteration in range(5):
            # Fill the slots without touching saved data. Prime only the first two test prefixes.
            for script, n, tokens in [('holdout', 8, 16), ('bench', 2, 16), ('bench', 4, 128)]:
                row = group(script, n, tokens)
                f.write(row)
                f.flush()
                if n == 4:
                    t = json.loads(row)
                    print(iteration, t['aggregate'], t['median_decode'], t['ttft_max'],
                          [r['timings']['cache_n'] for r in t['rows']], flush=True)
