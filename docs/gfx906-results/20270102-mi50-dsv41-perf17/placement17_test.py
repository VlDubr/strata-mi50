"""Offline placement and response validation with synthetic records in memory."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import placement17 as p


def groups(changed, drift=False):
    plan = enumerate(p.PERM) if drift else ((r, range(n)) for n in p.LEVELS for r in range(5))
    result = []
    for r, ids in plan:
        rows = []
        for j, i in enumerate(ids):
            tokens = 37 if i == 4 else 36
            n = i + (100 if i in changed else 0)
            rows.append(dict(i=j, finish="length", sha256=f"{n:064x}",
                             usage=dict(prompt_tokens=tokens, completion_tokens=128, total_tokens=tokens+128,
                                        prompt_tokens_details=dict(cached_tokens=tokens-1),
                                        completion_tokens_details=dict(reasoning_tokens=0)),
                             timings=dict(cache_n=tokens-1, predicted_n=128, prompt_n=1)))
        group = dict(n=len(ids), model=p.MODEL, repeat=r, total=128*len(ids), rows=rows[::-1])
        if drift:
            group["ids"] = list(ids)
        result.append(group)
    return result


def counters(reserve, moved):
    lines = []
    gpu_bytes = 0
    for g in range(4):
        value = 30000000000 - 11151360*moved
        budget = value + 1000
        gpu_bytes += value
        lines.append(f"ds4 mem17 phase=place gpu={g} free={budget + reserve*p.MIB} total=34342961152 "
                     f"reserve={reserve*p.MIB} budget={budget}")
        lines.append(f"ds4 mem17 phase=ready gpu={g} layers=10 resident={2640-moved} cpu={1200+moved} "
                     f"seq=8 total=34342961152 free=500000000 experts={value}")
    for lane, value in (("cpu_all", sum(p.EXPERT_BYTES)-gpu_bytes), ("gpu_all", gpu_bytes)):
        lines.append(f"ds4 loadphases17 phase=gpu_begin lane={lane} payload={value} resident=0")
    return "\n".join(lines)


class Placement(unittest.TestCase):
    def setUp(self):
        changed = {2, 3, 4, 6}
        self.profiles = {}
        self.files = {}
        for tag in ("p17j", "p17k", "p17ka"):
            flags = {"DS4_MI50_FUSE_PUBLISH": "2" if tag == "p17j" else "3"}
            prof = dict(changes_from_perf16e=flags, binary_sha256="b"*64, source_package_sha256="a"*64)
            if tag != "p17j":
                flags["DS4_MI50_EGWARM17"] = "1"
            if tag == "p17ka":
                prof["reserve_mib"] = 590
                flags["DS4_PLACE_HASH"] = "1"
            self.profiles[tag] = prof
            self.files[tag+"-decode.jsonl"] = groups(changed if tag == "p17k" else set())
            self.files[tag+"-counters.log"] = counters(prof.get("reserve_mib", 600), int(tag == "p17k"))
        self.files["p17k-drift.jsonl"] = groups(changed, True)
        self.files["p17k-short-counters.log"] = self.files.pop("p17k-counters.log") + "\nds4 egwarm17 load=0 rows=0 ms=0.2"
        self.files["p17k-stop-counters.log"] = "ds4 egwarm17 save=1 rows=50112 cached=50112 ms=17.78"
        self.files["p17ka-counters.log"] += "\nds4: placement hash abcdef0123456789\nds4 egwarm17 load=1 rows=50112 ms=2"

    def report(self, tags=()):
        files = {k: "\n".join(map(json.dumps, v)) if isinstance(v, list) else v for k, v in self.files.items()}
        files["profiles.json"] = json.dumps(self.profiles)
        with patch.object(Path, "exists", lambda f: f.name in files), \
             patch.object(Path, "read_text", lambda f, encoding: files[f.name]):
            return p.report(Path("fixture"), tags)

    def test_controls_permutations_and_optional_tag(self):
        out = self.report(["p17ka"])
        self.assertEqual([x["matches"] for x in out["pairs"]], [45, 75, 45])
        self.assertEqual(out["pairs"][0]["changed_by_client"], {2: 10, 3: 10, 4: 5, 6: 5})
        self.assertEqual(out["pairs"][0]["matches_by_n"], {1: 5, 2: 10, 4: 10, 8: 20})
        self.assertEqual(out["pairs"][1]["deltas"][0]["reserve"], -10*p.MIB)
        self.assertIsNone(out["pairs"][1]["same_placement_hash"])
        self.assertEqual(out["setups"]["p17ka"]["load"]["rows"], 50112)
        self.assertEqual(out["setups"]["p17k"]["save"]["rows"], 50112)
        drift = out["drift"]["p17k"]
        self.assertEqual(len(drift["groups"]), 9)
        self.assertEqual([v["matches"] for v in drift["checks"].values()], [5, 26, 5])
        with redirect_stdout(io.StringIO()) as table:
            p.table(out)
        self.assertIn("26/26", table.getvalue())
        del self.files["p17ka-decode.jsonl"]
        self.assertEqual(len(self.report()["pairs"]), 1)

    def test_bad_control(self):
        data = self.files["p17j-decode.jsonl"]
        for field, value in (("sha256", "z"*64), ("sha256", "a"*64), ("i", 1), ("finish", "stop")):
            with self.subTest(field=field), patch.dict(data[0]["rows"][0], {field: value}), self.assertRaises(ValueError):
                self.report()
        for bad in (data[:-1], data+[data[0]]):
            with patch.dict(self.files, {"p17j-decode.jsonl": bad}), self.assertRaises(ValueError):
                self.report()

    def test_bad_drift_and_valid_new_response(self):
        data = self.files["p17k-drift.jsonl"]
        row = data[0]["rows"][0]
        with patch.dict(row, {"sha256": "e"*64}):
            self.assertEqual(self.report()["drift"]["p17k"]["checks"]["p17k"]["matches"], 25)
        for obj, change in ((data[3], {"ids": [2, 3]}), (row["timings"], {"cache_n": 0}),
                            (row["usage"], {"total_tokens": 1}), (row, {"i": -1})):
            with patch.dict(obj, change), self.assertRaises(ValueError):
                self.report()
        data.pop()
        with self.assertRaises(ValueError):
            self.report()

    def test_bad_memory(self):
        name = "p17j-counters.log"
        original = self.files[name]
        for old, new in (("gpu=0", "gpu=1"), ("budget=30000001000", "budget=3"),
                         ("resident=2640", "resident=2641"), ("payload=", "payload=9"),
                         ("phase=ready", "phase=missing")):
            with self.subTest(field=old), patch.dict(self.files, {name: original.replace(old, new, 1)}), \
                 self.assertRaises(ValueError):
                self.report()
        with patch.dict(self.files, {"p17j-short-counters.log": original.replace("free=500000000", "free=1")}), \
             self.assertRaises(ValueError):
            self.report()
        with patch.dict(self.profiles["p17j"], {"reserve_mib": 590}), self.assertRaises(ValueError):
            self.report()
        self.files["p17k-stop-counters.log"] = "ds4 egwarm17 save=1 rows=511 cached=50112 ms=17"
        with self.assertRaises(ValueError):
            self.report()


if __name__ == "__main__":
    unittest.main()
