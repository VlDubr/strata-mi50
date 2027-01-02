"""Run python -B engram17_test.py next to engram17.py."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import engram17 as e


def fixture(cohort=0, tag='p17j', workers=16):
    files = {}
    t = 1798837200
    for size in e.SIZES:
        name = f'{tag}eng-{size}'
        answers = files[name + '.jsonl'] = []
        counts = files[name + '-egcounts.jsonl'] = []
        files[name + '-thermal.json'] = dict(size=size, seconds=15, nvme_read_mib=2, pauses=[1])
        for i, label in enumerate(e.CASES):
            h = e.digest(str([size, cohort, i]))
            common = dict(input_hash=h, step=i, sha256=e.expected_hash(size), cache_n=0)
            answers.append(dict(case=label, valid=True, blocks=10, prompt_n=size,
                                completion_tokens=3, prompt_ms=500, ttft=.6, seconds=1,
                                prefill_tps=2*size, **common))
            def point(n, stamp):
                return [stamp, workers, n, 144*n, 4096*n, n, 8192*n, n*2]
            before = point(100 + (i > 1), t)
            after = point(100 + (i >= 1), t+2)
            counts.append(dict(correct=True, finish='stop', before=before, after=after, **common))
            t += 3
    return files


def write_files(root, files):
    for name, data in files.items():
        path = root / name
        if name.endswith('.jsonl'):
            text = ''.join(json.dumps(row) + '\n' for row in data)
        else:
            text = json.dumps(data)
        path.write_text(text, encoding='utf-8')


def sample_profiles():
    return {
        'p17j': {'changes_from_perf16e': {'DS4_ENGRAM_CACHE_MB': '2048'}},
        'p17k': {'changes_from_perf16e': {'DS4_ENGRAM_CACHE_MB': '2048'}},
        'p17ka': {'changes_from_perf16e': {'DS4_ENGRAM_CACHE_MB': '2048', 'DS4_PLACE_HASH': '1'}},
        'p17kb': {'changes_from_perf16e': {'DS4_ENGRAM_CACHE_MB': '2048', 'DS4_ENGRAM_THREADS': '64'}},
        'p17kc': {'changes_from_perf16e': {'DS4_ENGRAM_CACHE_MB': '2048'}},
        'p17kd': {'changes_from_perf16e': {'DS4_ENGRAM_CACHE_MB': '2048', 'DS4_ENGRAM_THREADS': '16'}},
    }


class AuditTests(unittest.TestCase):
    def run_data(self, files, cohort=0):
        with patch.object(e, 'read', side_effect=lambda path: files[path.name]), \
                patch.object(e.Path, 'exists', return_value=False):
            return e.analyze(e.HERE, 'p17j', cohort)

    def test_deltas(self):
        run = self.run_data(fixture())
        group = run['sizes'][0]
        self.assertIsNone(group['probes'][0]['io']['worker_read_amplification'])
        r = group['probes'][1]['io']
        self.assertEqual(r['worker_reads'], 1)
        self.assertEqual(r['worker_logical_bytes'], 144)
        self.assertEqual(r['worker_write_bytes'], 1)
        self.assertEqual(r['process_write_bytes'], 2)
        self.assertEqual(r['worker_4k_equivalents_per_read'], 1)
        self.assertEqual(r['worker_read_amplification'], 4096/144)
        self.assertEqual(r['worker_read_mib_s'], 4096/(2*e.MIB))
        self.assertEqual(r['process_minus_worker_bytes'], 4096)
        self.assertEqual(group['first_to_last']['worker_reads'], 1)

    def test_prefixes(self):
        run = self.run_data(fixture())
        ref = self.run_data(fixture(1), 1)
        self.assertIn('different', e.compare(run, ref))
        self.assertIn('same', e.compare(run, run))
        ref['declared_prefix_set'] = 0
        with self.assertRaises(e.AuditError):
            e.compare(run, ref)

    def test_cli_json(self):
        files = fixture()
        with patch.object(e, 'read', side_effect=lambda path: files[path.name]), \
                patch.object(e.Path, 'exists', return_value=False), \
                patch.object(e.sys, 'argv', ['engram17.py', '--prefix-set', '0']), \
                patch.object(e.sys, 'stdout', new_callable=io.StringIO) as stream:
            e.main()
            result = json.loads(stream.getvalue())
        self.assertEqual(len(result['run']['sizes']), 3)
        self.assertEqual(result['run']['tag'], 'p17j')

    def test_bad_rows(self):
        for suffix, key, value in [('', 'case', 'B'), ('', 'valid', False),
                                   ('', 'completion_tokens', 17), ('', 'cache_n', 2),
                                   ('', 'prompt_n', 1), ('', 'input_hash', '0'*64),
                                   ('-egcounts', 'correct', False), ('-egcounts', 'finish', 'length'),
                                   ('-egcounts', 'sha256', 'a'*64), ('-egcounts', 'cache_n', 1)]:
            files = fixture()
            files['p17jeng-1024' + suffix + '.jsonl'][0][key] = value
            with self.subTest(key=key), self.assertRaises(e.AuditError):
                self.run_data(files)
        for col in range(8):
            files = fixture()
            files['p17jeng-1024-egcounts.jsonl'][1]['after'][col] = 0
            with self.subTest(col=col), self.assertRaises(e.AuditError):
                self.run_data(files)
        files = fixture()
        files['p17jeng-1024.jsonl'].pop()
        with self.assertRaises(e.AuditError):
            self.run_data(files)

    def test_filtered_monitor(self):
        origin = '2027-01-02T00:00:00+03:00'
        t = e.datetime.fromisoformat(origin).timestamp()
        samples = [[t+n, 16, n, 144*n, 4096*n, 0, 4096*n, n] for n in (10, 15, 20, 25, 30)]
        events = [['00:00:10', 'power set 105000000'], ['00:00:15', 'begin p17j-131072'],
                  ['00:00:25', 'timing p17j-131072'], ['00:00:30', 'power restored']]
        with patch.object(e, 'read', side_effect=[samples, {'p17jlive': dict(rc=0, events=events)}]):
            r = e.monitor(e.HERE, 'p17j', origin)
        self.assertIsNone(r['io']['worker_write_bytes'])
        self.assertEqual(r['io']['process_write_bytes'], 20)
        short, power = r['windows']
        self.assertEqual(short['samples'], 1)
        self.assertNotIn('io', short)
        self.assertEqual(power['samples'], 3)
        self.assertEqual(power['io']['worker_reads'], 10)

    def test_bad_files(self):
        for text in ['{}\n{', '{}', '{"a":1,"a":2}\n', 'NaN\n']:
            with patch.object(e.Path, 'read_text', return_value=text), self.assertRaises(ValueError):
                e.read(e.HERE / 'fake.jsonl')

    def test_width_profiles_compare_and_monitor(self):
        origin = '2027-01-02T00:00:00+03:00'
        t = e.datetime.fromisoformat(origin).timestamp()
        events = {
            'p17jlive': dict(rc=0, events=[['00:00:10', 'power set 105000000'], ['00:00:30', 'power restored']]),
            'p17kblive': dict(rc=0, events=[['00:00:10', 'power set 105000000'], ['00:00:30', 'power restored']]),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {'profiles.json': sample_profiles(), 'power-events.json': events}
            files.update(fixture(0, 'p17j', 16))
            files.update(fixture(1, 'p17kb', 64))
            files.update(fixture(2, 'p17kc', 16))
            files.update(fixture(3, 'p17kd', 16))
            files['p17j-egio.jsonl'] = [[t+n, 16, n, 144*n, 4096*n, 0, 4096*n, n] for n in (10, 15, 20, 25, 30)]
            files['p17kb-egio.jsonl'] = [[t+n, 64, n, 144*n, 4096*n, 0, 4096*n, n] for n in (10, 15, 20, 25, 30)]
            write_files(root, files)

            run64 = e.analyze(root, 'p17kb', 1, origin)
            ref16 = e.analyze(root, 'p17j', 0, origin)
            self.assertEqual(run64['engram_workers'], 64)
            self.assertEqual(run64['monitor']['engram_workers'], 64)
            self.assertEqual(run64['monitor']['windows'][0]['samples'], 3)
            self.assertEqual(ref16['engram_workers'], 16)
            self.assertEqual(ref16['monitor']['engram_workers'], 16)
            self.assertIn('different', e.compare(run64, ref16))
            self.assertEqual(e.analyze(root, 'p17kc', 2)['engram_workers'], 16)
            self.assertEqual(e.analyze(root, 'p17kd', 3)['engram_workers'], 16)

            with patch.object(e, 'HERE', root), \
                    patch.object(e.sys, 'argv', ['engram17.py', '--tag', 'p17kb', '--prefix-set', '1',
                                                 '--reference', 'p17j', '--reference-prefix-set', '0',
                                                 '--event-midnight', origin]), \
                    patch.object(e.sys, 'stdout', new_callable=io.StringIO) as stream:
                e.main()
                payload = json.loads(stream.getvalue())
            self.assertEqual(payload['run']['engram_workers'], 64)
            self.assertEqual(payload['reference']['engram_workers'], 16)
            self.assertIn('different', payload['comparison'])

            # Manual prefix-set hint stays strictly checked across 64 vs 16 comparison.
            with patch.object(e, 'HERE', root), \
                    patch.object(e.sys, 'argv', ['engram17.py', '--tag', 'p17kb', '--prefix-set', '0',
                                                 '--reference', 'p17j', '--reference-prefix-set', '0']), \
                    self.assertRaises(e.AuditError):
                e.main()
            with patch.object(e, 'HERE', root), \
                    patch.object(e.sys, 'argv', ['engram17.py', '--tag', 'p17kb', '--prefix-set', '1',
                                                 '--reference', 'p17j']), \
                    self.assertRaises(e.AuditError):
                e.main()
            with patch.object(e, 'HERE', root), \
                    patch.object(e.sys, 'argv', ['engram17.py', '--tag', 'p17kb']), \
                    patch.object(e.sys, 'stderr', new_callable=io.StringIO), \
                    self.assertRaises(SystemExit):
                e.main()

    def test_width_mismatches_rejected(self):
        origin = '2027-01-02T00:00:00+03:00'
        t = e.datetime.fromisoformat(origin).timestamp()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_files(root, {'profiles.json': sample_profiles()})

            # 64-declared tag rejects 16, 32, and mixed 64/16 snapshots.
            for bad in (16, 32, 63, 65):
                write_files(root, fixture(1, 'p17kb', bad))
                with self.subTest(tag='p17kb', workers=bad), self.assertRaises(e.AuditError):
                    e.analyze(root, 'p17kb', 1)
            mixed = fixture(1, 'p17kb', 64)
            mixed['p17kbeng-1024-egcounts.jsonl'][2]['after'][1] = 16
            write_files(root, mixed)
            with self.assertRaises(e.AuditError):
                e.analyze(root, 'p17kb', 1)

            # 64-declared tag with valid 64 probes still rejects 16-worker monitor samples.
            write_files(root, fixture(1, 'p17kb', 64))
            write_files(root, {'p17kb-egio.jsonl': [[t+10, 64, 1, 144, 4096, 0, 4096, 1],
                                                    [t+15, 16, 2, 288, 8192, 0, 8192, 2]]})
            with self.assertRaises(e.AuditError):
                e.analyze(root, 'p17kb', 1)
            with self.assertRaises(e.AuditError):
                e.monitor(root, 'p17kb', None)

            # 16-worker profiles (existing and new without explicit width) reject 64 in probes and monitor.
            for tag in ('p17j', 'p17k', 'p17ka', 'p17kc', 'p17kd'):
                write_files(root, fixture(0, tag, 64))
                with self.subTest(tag=tag, mode='probe'), self.assertRaises(e.AuditError):
                    e.analyze(root, tag, 0)
                write_files(root, {tag + '-egio.jsonl': [[t+10, 64, 1, 144, 4096, 0, 4096, 1],
                                                         [t+15, 64, 2, 288, 8192, 0, 8192, 2]]})
                with self.subTest(tag=tag, mode='monitor'), self.assertRaises(e.AuditError):
                    e.monitor(root, tag, None)

    def test_repeat_aliases_and_unknown_tags(self):
        profiles = sample_profiles()
        for tag, expected_base, expected_width, is_repeat in [
            ('p17j', 'p17j', 16, False),
            ('p17jr', 'p17j', 16, True),
            ('p17ka', 'p17ka', 16, False),
            ('p17kar', 'p17ka', 16, True),
            ('p17kb', 'p17kb', 64, False),
            ('p17kbr', 'p17kb', 64, True),
            ('p17kcr', 'p17kc', 16, True),
        ]:
            base, prof, repeat = e.resolve_profile(profiles, tag)
            self.assertEqual((base, e.profile_workers(prof), repeat),
                             (expected_base, expected_width, is_repeat))

        for bad_tag in ('p17r', 'p17jrr', 'p17karr', 'p17kbrr', 'p17jx', 'p17kax',
                        'p17kbx', 'p17l', 'p17lr', 'p17', 'p17J', 'p17j1'):
            with self.subTest(bad_tag=bad_tag), self.assertRaises(e.AuditError):
                e.resolve_profile(profiles, bad_tag)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_files(root, {'profiles.json': profiles})
            write_files(root, fixture(0, 'p17jr', 16))
            write_files(root, fixture(1, 'p17kar', 16))
            write_files(root, fixture(2, 'p17kbr', 64))
            self.assertEqual(e.analyze(root, 'p17jr', 0)['engram_workers'], 16)
            self.assertEqual(e.analyze(root, 'p17kar', 1)['engram_workers'], 16)
            self.assertEqual(e.analyze(root, 'p17kbr', 2)['engram_workers'], 64)
            write_files(root, fixture(2, 'p17kbr', 16))
            with self.assertRaises(e.AuditError):
                e.analyze(root, 'p17kbr', 2)
            write_files(root, fixture(1, 'p17kar', 64))
            with self.assertRaises(e.AuditError):
                e.analyze(root, 'p17kar', 1)

    def test_corrupt_profiles(self):
        for bad in ('32', '0', '1', '2', '', '064', '64 ', ' 64', 'abc', 64, 16, None, True):
            prof = {'changes_from_perf16e': {'DS4_ENGRAM_THREADS': bad}}
            with self.subTest(bad=bad), self.assertRaises(e.AuditError):
                e.profile_workers(prof)
        for bad_entry in (None, {}, {'changes_from_perf16e': []}, {'changes_from_perf16e': None}, 'bad'):
            with self.subTest(bad_entry=bad_entry), self.assertRaises(e.AuditError):
                e.profile_workers(bad_entry)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(e, 'HERE', root), self.assertRaises(e.AuditError):
                e.load_profiles(root)
            for raw in ('[]', '{"p17j":1,"p17j":2}', '{"p17j":NaN}', '{bad'):
                (root / 'profiles.json').write_text(raw, encoding='utf-8')
                with self.subTest(raw=raw), self.assertRaises(e.AuditError):
                    e.load_profiles(root)


if __name__ == '__main__':
    unittest.main()
