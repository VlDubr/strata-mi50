"""Run python -B engram17_test.py next to engram17.py."""
import io
import json
import unittest
from unittest.mock import patch
import engram17 as e


def fixture(cohort=0):
    files = {}
    t = 1798837200
    for size in e.SIZES:
        name = f'p17jeng-{size}'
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
                return [stamp, 16, n, 144*n, 4096*n, n, 8192*n, n*2]
            before = point(100 + (i > 1), t)
            after = point(100 + (i >= 1), t+2)
            counts.append(dict(correct=True, finish='stop', before=before, after=after, **common))
            t += 3
    return files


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


if __name__ == '__main__':
    unittest.main()
