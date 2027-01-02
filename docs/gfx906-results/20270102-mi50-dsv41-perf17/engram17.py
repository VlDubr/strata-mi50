"""Audit serial Engram probes without importing the client or contacting the service.

Run python -B engram17.py --tag p17j --prefix-set 0
Supply the actual prefix set from the launch command. Use --reference and
--reference-prefix-set to compare a second deployment. Optional --event-midnight
takes local midnight with an explicit UTC offset for the first event day.
"""
import argparse
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys

HERE = Path(__file__).resolve().parent
PROFILES = 'profiles.json'
SIZES = (1024, 8192, 16384)
CASES = ('A', 'B', 'A2', 'B2')
MIB = 1024**2
DEFAULT_WORKERS = 16
WORKERS = (16, 64)
ALLOWED_WORKERS = {'16': 16, '64': 64}


class AuditError(ValueError):
    pass


def check(ok, reason):
    if not ok:
        raise AuditError(reason)


def number(n):
    return type(n) in (float, int) and math.isfinite(n)


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def expected_hash(size):
    # The dispatch code is drawn before the prefix labels.
    rng = random.Random(digest(json.dumps(['engram17', 41, size])))
    return digest(str(rng.randrange(10000000, 100000000)))


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), 'duplicate key')
    return obj


def _parse_json(s):
    def invalid(_):
        raise ValueError('invalid number')
    return json.loads(s, object_pairs_hook=unique, parse_constant=invalid)


def read(path):
    s = path.read_text(encoding='utf-8-sig')
    if path.suffix == '.jsonl':
        check(s.endswith('\n'), 'missing final newline')
        return [_parse_json(line) for line in s.splitlines()]
    return _parse_json(s)


def load_profiles(root):
    for base in ((root,) if root == HERE else (root, HERE)):
        path = base / PROFILES
        try:
            data = _parse_json(path.read_text(encoding='utf-8-sig'))
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as exc:
            detail = str(exc) if isinstance(exc, AuditError) else type(exc).__name__
            raise AuditError(f'{PROFILES} — {detail}') from None
        check(type(data) is dict, 'profiles schema')
        return data
    raise AuditError('missing profiles.json')


def resolve_profile(profiles, tag):
    check(type(tag) is str and bool(re.fullmatch('p17[a-z]+', tag)), 'tag')
    check(type(profiles) is dict, 'profiles schema')
    if tag in profiles:
        return tag, profiles[tag], False
    if tag.endswith('r') and len(tag) > 4:
        base = tag[:-1]
        if base in profiles:
            return base, profiles[base], True
    raise AuditError('unknown profile')


def profile_workers(profile):
    check(type(profile) is dict, 'profile schema')
    changes = profile.get('changes_from_perf16e')
    check(type(changes) is dict, 'profile changes schema')
    if 'DS4_ENGRAM_THREADS' not in changes:
        return DEFAULT_WORKERS
    raw = changes['DS4_ENGRAM_THREADS']
    check(type(raw) is str and raw in ALLOWED_WORKERS, 'engram worker width')
    return ALLOWED_WORKERS[raw]


def expected_workers(root, tag):
    _, profile, _ = resolve_profile(load_profiles(root), tag)
    return profile_workers(profile)


def snapshot(r, workers=DEFAULT_WORKERS):
    check(type(workers) is int and workers in WORKERS, 'worker width')
    check(type(r) is list and len(r) == 8 and number(r[0]) and r[0] > 0
          and all(type(v) is int and v >= 0 for v in r[1:]), 'counter schema')
    check(r[1] == workers and r[3] == r[2] * 144, 'worker count or read size')


def monotone(a, b):
    check(a[0] < b[0] and all(x <= y for x, y in zip(a[2:], b[2:])),
          'counter reset or time reversal')


def delta(a, b, filtered=False):
    monotone(a, b)
    calls, chars, disk, writes, proc, proc_writes = [y-x for x, y in zip(a[2:], b[2:])]
    elapsed = b[0] - a[0]
    return dict(seconds=elapsed, worker_reads=calls, worker_logical_bytes=chars,
                worker_read_bytes=disk, worker_write_bytes=None if filtered else writes,
                process_read_bytes=proc, process_write_bytes=proc_writes,
                process_minus_worker_bytes=proc-disk,
                worker_bytes_per_read=disk/calls if calls else None,
                worker_4k_equivalents_per_read=disk/(4096*calls) if calls else None,
                worker_read_amplification=disk/chars if chars else None,
                worker_read_mib_s=disk/MIB/elapsed, process_read_mib_s=proc/MIB/elapsed,
                worker_reads_s=calls/elapsed)


def probe(root, tag, size, workers=None):
    if workers is None:
        workers = expected_workers(root, tag)
    prefix = tag + 'eng-' + str(size)
    answers, counters, thermal = [read(root / (prefix + ext)) for ext in
                                 ('.jsonl', '-egcounts.jsonl', '-thermal.json')]
    check(len(answers) == len(counters) == 4, 'expected four probes')
    out = []
    previous = None
    for i, (a, c) in enumerate(zip(answers, counters)):
        check(a['case'] == CASES[i] and a['step'] == c['step'] == i, 'case order')
        check(a['valid'] is True and c['correct'] is True and c['finish'] == 'stop',
              'inexact answer')
        check(a['sha256'] == c['sha256'] == expected_hash(size), 'dispatch code hash')
        check(a['input_hash'] == c['input_hash'] and re.fullmatch('[a-f0-9]{64}', a['input_hash']),
              'input hash')
        check(all(type(v) is int for v in (a['prompt_n'], a['completion_tokens'], a['cache_n'],
                                            c['cache_n'], a['blocks'], a['step'], c['step']))
              and a['prompt_n'] == size and a['cache_n'] == c['cache_n'] == 0
              and 1 <= a['completion_tokens'] <= 16 and a['blocks'] >= 4, 'token or block counts')
        check(all(number(a[k]) and a[k] > 0 for k in ('prompt_ms', 'prefill_tps', 'ttft', 'seconds'))
              and a['ttft'] <= a['seconds']
              and math.isclose(a['prefill_tps'], 1000*size/a['prompt_ms']), 'timings')
        lo, hi = c['before'], c['after']
        snapshot(lo, workers)
        snapshot(hi, workers)
        if previous is not None:
            monotone(previous, lo)
        previous = hi
        io = delta(lo, hi)
        check(io['worker_read_bytes'] <= io['process_read_bytes']
              and io['worker_write_bytes'] <= io['process_write_bytes'], 'worker exceeds process')
        out.append(dict(case=a['case'], input_hash=a['input_hash'], output_hash=a['sha256'],
                        completion_tokens=a['completion_tokens'], cache_n=0, exact=True,
                        ttft_s=a['ttft'], request_s=a['seconds'], prefill_tps=a['prefill_tps'],
                        io=io))
    check(len({a['input_hash'] for a in answers}) == 4, 'duplicate input')
    check(len({(a['blocks'], a['completion_tokens']) for a in answers}) == 1, 'body or usage')
    check(thermal['size'] == size and number(thermal['seconds']) and thermal['seconds'] > 0
          and number(thermal['nvme_read_mib']) and thermal['nvme_read_mib'] >= 0
          and all(number(p) and p >= 0 for p in thermal['pauses'])
          and sum(thermal['pauses']) <= thermal['seconds'], 'thermal summary')
    return dict(prompt_tokens=size, blocks=answers[0]['blocks'], probes=out,
                first_to_last=delta(counters[0]['before'], counters[-1]['after']),
                device_read_mib=thermal['nvme_read_mib'], harness_s=thermal['seconds'],
                device_read_mib_s=thermal['nvme_read_mib']/thermal['seconds'],
                pause_s=sum(thermal['pauses']), pause_count=len(thermal['pauses']))


def observation(samples, start, end, interior=False):
    selected = [s for s in samples if start + 1 <= s[0] < end] if interior else samples
    result = dict(start=start, end=end, samples=len(selected))
    if len(selected) >= 2:
        result.update(first=selected[0][0], last=selected[-1][0],
                      io=delta(selected[0], selected[-1], True))
    return result


def monitor(root, tag, midnight, workers=None):
    if workers is None:
        workers = expected_workers(root, tag)
    samples = read(root / (tag + '-egio.jsonl'))
    check(len(samples) >= 2, 'short monitor log')
    for i, s in enumerate(samples):
        snapshot(s, workers)
        check(s[5] == 0, 'unexpected monitor filter')
        if i:
            monotone(samples[i-1], s)
    result = observation(samples, samples[0][0], samples[-1][0])
    result['engram_workers'] = workers
    result['max_sample_gap_s'] = max(b[0]-a[0] for a, b in zip(samples, samples[1:]))
    if midnight is None:
        return result
    origin = datetime.fromisoformat(midnight)
    check(origin.utcoffset() is not None and origin.time() == datetime.min.time(), 'invalid midnight')
    intervals = []
    for key, run in read(root / 'power-events.json').items():
        if not key.startswith(tag):
            continue
        pending = {}
        last = 0
        for stamp, text in run['events']:
            clock = datetime.strptime(stamp, '%H:%M:%S')
            t = (origin + timedelta(hours=clock.hour, minutes=clock.minute,
                                    seconds=clock.second)).timestamp()
            while t < last:
                t += 86400
            last = t
            if text.startswith('power set '):
                pending['power'] = t
            elif text.startswith('begin '):
                pending[text[6:]] = t
            elif text == 'power restored' or text.startswith('timing '):
                name = 'power' if text == 'power restored' else text[7:]
                if name in pending:
                    # HH:MM:SS is truncated to whole seconds. Exclude boundary bins.
                    start = pending.pop(name)
                    if start < t and start <= samples[-1][0] and t >= samples[0][0]:
                        intervals.append(dict(run=key, window=name, rc=run['rc'],
                                              engram_workers=workers,
                                              **observation(samples, start, t, interior=True)))
    result['windows'] = intervals
    result['event_midnight'] = midnight
    return result


def analyze(root, tag, cohort, midnight=None):
    check(type(tag) is str and bool(re.fullmatch('p17[a-z]+', tag))
          and type(cohort) is int and 0 <= cohort < 6, 'tag or prefix set')
    workers = expected_workers(root, tag)
    groups = []
    for size in SIZES:
        try:
            groups.append(probe(root, tag, size, workers))
        except (ValueError, KeyError, TypeError, IndexError, OSError, OverflowError) as exc:
            detail = str(exc) if isinstance(exc, AuditError) else type(exc).__name__
            raise AuditError(f'{tag} size {size} — {detail}') from None
    result = dict(tag=tag, declared_prefix_set=cohort, engram_workers=workers,
                  seed=41, salt='engram17', sizes=groups)
    if (root / (tag + '-egio.jsonl')).exists():
        result['monitor'] = monitor(root, tag, midnight, workers)
    return result


def compare(run, ref):
    same = run['declared_prefix_set'] == ref['declared_prefix_set']
    for group, control in zip(run['sizes'], ref['sizes']):
        if not same:
            check({a['input_hash'] for a in group['probes']}.isdisjoint(
                b['input_hash'] for b in control['probes']), 'overlapping prefix inputs')
        check(group['blocks'] == control['blocks'], 'different body lengths')
        for a, b in zip(group['probes'], control['probes']):
            check((a['input_hash'] == b['input_hash']) == same, 'prefix set or input mismatch')
            check(a['output_hash'] == b['output_hash'] and a['completion_tokens'] == b['completion_tokens'],
                  'reference answer or usage')
    return 'same inputs' if same else 'different prefixes, matched block counts and answers'


NOTES = [
    'The launcher supplies the prefix set. The clients retain hashes and validated token counts, not raw usage or prompts.',
    'Zero cache_n excludes KV reuse. Engram rows and OS pages may already be warm.',
    'Per-request counters include the active check and generation. They cannot isolate prompt reads from decode reads.',
    'Rates use elapsed counter time including sampling overhead and any pauses. First to last includes inter-request gaps.',
    'Linux read_bytes measures charged storage bytes. The 4 KiB equivalents are not physical operation counts. Amplification divides worker storage bytes by 144 times reads.',
    'Device totals span the harness and include other activity. Process and task snapshots are sequential.',
    'The optional monitor samples roughly every five seconds and suppresses unchanged samples. It selects workers with zero writes. Worker writes are unknown there.',
    'Deployments may import earlier snapshots. The probes do not establish which cache supplied a row.',
    'Power windows use only interior observations and can overlap. A lone start has no inferred end. Each run starts on the supplied event date.'
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', default='p17j')
    parser.add_argument('--prefix-set', type=int, required=True)
    parser.add_argument('--reference')
    parser.add_argument('--reference-prefix-set', type=int)
    parser.add_argument('--event-midnight')
    args = parser.parse_args()
    check(bool(args.reference) == (args.reference_prefix_set is not None), 'reference options')
    run = analyze(HERE, args.tag, args.prefix_set, args.event_midnight)
    report = dict(notes=NOTES, run=run)
    if args.reference:
        ref = analyze(HERE, args.reference, args.reference_prefix_set, args.event_midnight)
        report.update(reference=ref, comparison=compare(run, ref))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, TypeError, IndexError, OSError, OverflowError) as exc:
        reason = str(exc) if isinstance(exc, AuditError) else type(exc).__name__
        sys.exit('Engram audit failed - ' + reason)
