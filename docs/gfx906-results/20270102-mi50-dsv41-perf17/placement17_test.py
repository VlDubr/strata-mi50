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


def counters(reserve, moved, budgets=None, caps_mib=None, experts=None):
    lines = []
    gpu_bytes = 0
    for g in range(4):
        cap = caps_mib[g]*p.MIB if caps_mib is not None else None
        if budgets is None:
            value = 30000000000 - 11151360*moved
            budget = value + 1000
        else:
            budget = budgets[g]
            effective = min(budget, cap) if cap is not None else budget
            value = experts[g] if experts is not None else effective - 1000
        gpu_bytes += value
        lines.append(f"ds4 mem17 phase=place gpu={g} free={budget + reserve*p.MIB} total=34342961152 "
                     f"reserve={reserve*p.MIB} budget={budget}")
        if cap is not None:
            effective = min(budget, cap)
            lines.append(f"ds4 placecap17 group={g} gpu={g} available={budget} cap={cap} effective={effective}")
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

    def add_capped_profile(self, tag="p17kb", caps=(28926, 29050, 29114, 28680), budgets=None,
                           experts=None, reserve=600, extra_log=True):
        caps_str = ",".join(map(str, caps))
        flags = {"DS4_MI50_FUSE_PUBLISH": "3", "DS4_MI50_EGWARM17": "1",
                 "DS4_MI50_PLACE_CAP17_MIB": caps_str}
        prof = dict(changes_from_perf16e=flags, binary_sha256="b"*64, source_package_sha256="a"*64)
        if reserve != 600:
            prof["reserve_mib"] = reserve
        if budgets is None:
            budgets = [caps[0]*p.MIB + 10*p.MIB, caps[1]*p.MIB,
                       caps[2]*p.MIB + 4*p.MIB, caps[3]*p.MIB - 10*p.MIB]
        log = counters(reserve, 0, budgets=budgets, caps_mib=caps, experts=experts)
        self.profiles[tag] = prof
        self.files[tag+"-decode.jsonl"] = groups(set())
        self.files[tag+"-short-counters.log"] = log
        if extra_log:
            self.files[tag+"-counters.log"] = log
            self.files[tag+"-stop-counters.log"] = "ds4 egwarm17 save=1 rows=50112 cached=50112 ms=12.3"
        return log

    def test_placecap_valid_and_card_limited(self):
        caps = (28926, 29050, 29114, 28680)
        budgets = [caps[0]*p.MIB + 10*p.MIB, caps[1]*p.MIB,
                   caps[2]*p.MIB + 4*p.MIB, caps[3]*p.MIB - 10*p.MIB]
        experts = [caps[0]*p.MIB, caps[1]*p.MIB - 500, caps[2]*p.MIB - 1000, budgets[3] - 2000]
        self.add_capped_profile("p17kb", caps=caps, budgets=budgets, experts=experts)
        out = self.report(["p17kb"])
        kb = out["setups"]["p17kb"]
        self.assertEqual(kb["place_caps_mib"], list(caps))
        self.assertTrue(kb["card_limited"])
        self.assertEqual(kb["card_limited_gpus"], [3])
        self.assertEqual([c["card_limited"] for c in kb["cards"]], [False, False, False, True])
        self.assertEqual([c["effective_budget"] for c in kb["cards"]],
                         [caps[0]*p.MIB, caps[1]*p.MIB, caps[2]*p.MIB, budgets[3]])
        self.assertEqual([c["slack"] for c in kb["cards"]], [0, 500, 1000, 2000])
        self.assertNotIn("place_caps_mib", out["setups"]["p17j"])
        pair_j_kb = next(x for x in out["pairs"] if x["before"] == "p17j" and x["after"] == "p17kb")
        self.assertEqual(pair_j_kb["deltas"][0]["effective_budget"],
                         caps[0]*p.MIB - out["setups"]["p17j"]["cards"][0]["place"]["budget"])
        with redirect_stdout(io.StringIO()) as table:
            p.table(out)
        rendered = table.getvalue()
        self.assertIn("Place cap MiB", rendered)
        self.assertIn("Card limited", rendered)
        self.assertIn("yes (3)", rendered)
        self.assertIn("28926,29050,29114,28680", rendered)

        # Boundary flag values (1 and 65536) and card_limited=False when all cards reach cap.
        self.add_capped_profile("p17kc", caps=(1, 1, 1, 65536),
                                budgets=[2*p.MIB, p.MIB, 3*p.MIB, 65536*p.MIB],
                                experts=[p.MIB, p.MIB - 1, p.MIB - 2, 30000000000],
                                reserve=0, extra_log=False)
        # Ensure free <= total on GPU3 when budget is 65536 MiB.
        self.files["p17kc-short-counters.log"] = self.files["p17kc-short-counters.log"].replace(
            "total=34342961152", f"total={65536*p.MIB}")
        out2 = self.report(["p17kc"])
        kc = out2["setups"]["p17kc"]
        self.assertFalse(kc["card_limited"])
        self.assertEqual(kc["card_limited_gpus"], [])

    def test_bad_placecap_flag(self):
        self.add_capped_profile("p17kb")
        bad_values = (
            "", None, 28926, [28926, 29050, 29114, 28680],
            "28926,29050,29114", "28926,29050,29114,28680,1",
            "0,29050,29114,28680", "028926,29050,29114,28680",
            "28926, 29050,29114,28680", " 28926,29050,29114,28680",
            "28926,29050,29114,28680 ", "28926,29050,29114,28680\n",
            "28926,29050,29114,65537", "-1,29050,29114,28680",
            "+1,29050,29114,28680", "\u0661,29050,29114,28680",
            "28926,29050,29114,28680.0",
        )
        for bad in bad_values:
            with self.subTest(bad=bad), \
                 patch.dict(self.profiles["p17kb"]["changes_from_perf16e"],
                            {"DS4_MI50_PLACE_CAP17_MIB": bad}), \
                 self.assertRaises(ValueError):
                self.report(["p17kb"])

    def test_bad_placecap_logs(self):
        # Disallowed without profile flag (both in startup log and stop-only log).
        cap_line = "ds4 placecap17 group=0 gpu=0 available=30000001000 cap=30000001000 effective=30000001000"
        for name in ("p17j-counters.log", "p17k-stop-counters.log"):
            with self.subTest(no_flag=name), \
                 patch.dict(self.files, {name: self.files[name] + "\n" + cap_line}), \
                 self.assertRaises(ValueError):
                self.report()
        with patch.dict(self.files, {"p17j-counters.log": self.files["p17j-counters.log"] + "\nds4 placecap17"}), \
             self.assertRaises(ValueError):
            self.report()

        caps = (28926, 29050, 29114, 28680)
        budgets = [caps[0]*p.MIB + 10*p.MIB, caps[1]*p.MIB,
                   caps[2]*p.MIB + 4*p.MIB, caps[3]*p.MIB - 10*p.MIB]
        log = self.add_capped_profile("p17kb", caps=caps, budgets=budgets)
        no_caps_log = "\n".join(l for l in log.splitlines() if not l.startswith("ds4 placecap17 "))
        drop_one = "\n".join(l for l in log.splitlines() if not l.startswith("ds4 placecap17 group=3 "))
        dup_gpu0 = log + "\n" + next(l for l in log.splitlines() if l.startswith("ds4 placecap17 group=0 "))
        gpu0_line = next(l for l in log.splitlines() if l.startswith("ds4 placecap17 group=0 "))
        gpu3_line = next(l for l in log.splitlines() if l.startswith("ds4 placecap17 group=3 "))

        corruptions = {
            "missing_all": no_caps_log,
            "missing_one": drop_one,
            "duplicate_gpu": dup_gpu0,
            "group_mismatch": log.replace("group=0 gpu=0", "group=1 gpu=0", 1),
            "gpu_out_of_range": log.replace("group=3 gpu=3", "group=4 gpu=4", 1),
            "extra_field": log.replace(gpu0_line, gpu0_line + " extra=1", 1),
            "missing_field": log.replace(gpu0_line, gpu0_line.rsplit(" ", 1)[0], 1),
            "non_int_cap": log.replace(f"cap={caps[0]*p.MIB}", f"cap={caps[0]}MiB", 1),
            "leading_zero": log.replace(f"available={budgets[0]}", f"available=0{budgets[0]}", 1),
            "wrong_cap": log.replace(f"cap={caps[0]*p.MIB}", f"cap={caps[0]*p.MIB - 1}", 1),
            "wrong_available": log.replace(f"available={budgets[0]}", f"available={budgets[0] - 1}", 1),
            "wrong_effective_capped": log.replace(gpu0_line, gpu0_line.replace(
                f"effective={caps[0]*p.MIB}", f"effective={budgets[0]}"), 1),
            "wrong_effective_card_limited": log.replace(gpu3_line, gpu3_line.replace(
                f"effective={budgets[3]}", f"effective={caps[3]*p.MIB}"), 1),
            "experts_over_effective": counters(
                600, 0, budgets=budgets, caps_mib=caps,
                experts=[caps[0]*p.MIB + 1, caps[1]*p.MIB - 1000, caps[2]*p.MIB - 1000, budgets[3] - 1000]),
        }
        for label, bad_log in corruptions.items():
            with self.subTest(case=label), \
                 patch.dict(self.files, {"p17kb-short-counters.log": bad_log,
                                         "p17kb-counters.log": bad_log}), \
                 self.assertRaises(ValueError):
                self.report(["p17kb"])

        # Missing placecap17 in second *-counters.log with phase=place must fail.
        with patch.dict(self.files, {"p17kb-counters.log": no_caps_log}), self.assertRaises(ValueError):
            self.report(["p17kb"])
        # Stray placecap17 in stop-counters.log without phase=place must fail.
        with patch.dict(self.files, {"p17kb-stop-counters.log": self.files["p17kb-stop-counters.log"] + "\n" + gpu0_line}), \
             self.assertRaises(ValueError):
            self.report(["p17kb"])
        # Conflicting placecap17 across logs must fail.
        alt_budgets = [budgets[0] + p.MIB, budgets[1], budgets[2], budgets[3]]
        alt_log = counters(600, 0, budgets=alt_budgets, caps_mib=caps)
        with patch.dict(self.files, {"p17kb-counters.log": alt_log}), self.assertRaises(ValueError):
            self.report(["p17kb"])


if __name__ == "__main__":
    unittest.main()
