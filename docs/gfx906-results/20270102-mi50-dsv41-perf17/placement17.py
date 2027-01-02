#!/usr/bin/env python3
"""Compare stable warm 128-token responses, permutations and MI50 expert placement.

python -B placement17.py --table
python -B placement17.py p17ka p17kb
J and K are always included. Additional tags require a complete decode matrix.
This checks answers and placement. See summary17.py for rate and gap checks.
"""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
LEVELS = (1, 2, 4, 8)
PERM = ((2,), (3,), (4, 6), (3, 2), (6, 2, 0), (6, 2, 3, 4),
        (7, 6, 5, 4, 3, 2, 1, 0), (3, 4, 2, 6), (2,))
MODEL = "deepseek-v4.1-flash-1214-uncensored-iq2_xs"
# 384 experts per layer, ten layers per GPU. Sum 384*(2*gate+down)
# per GPU from 20261231-mi50x4-v0247-dsv41-perf3/types.txt.
EXPERT_BYTES = (43104337920, 43670568960, 44519915520, 43953684480)
MIB = 1 << 20


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def read_run(path, drift=False):
    expected = ({(len(ids), r) for r, ids in enumerate(PERM)} if drift else
                {(n, r) for n in LEVELS for r in range(5)})
    answers = {}
    seen = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        where = f"{path.name}:{line_no}"
        group = json.loads(line)
        n, r = group["n"], group["repeat"]
        require(type(n) is type(r) is int and (n, r) in expected - seen, f"{where} unexpected group")
        seen.add((n, r))
        ids = PERM[r] if drift else tuple(range(n))
        require(type(group["total"]) is int and group["model"] == MODEL and len(group["rows"]) == n and group["total"] == 128*n
                and not group.get("errors"), f"{where} inconsistent group")
        if drift or "ids" in group:
            require(group["ids"] == list(ids) and all(type(i) is int for i in group["ids"]),
                    f"{where} unexpected permutation")
        local = set()
        for row in group["rows"]:
            j = row["i"]
            require(type(j) is int and j in range(n) and j not in local, f"{where} invalid local index")
            local.add(j)
            i = ids[j]
            u, t = row["usage"], row["timings"]
            tokens = 37 if i == 4 else 36
            counts = (u["prompt_tokens"], u["completion_tokens"], u["total_tokens"],
                      u["prompt_tokens_details"]["cached_tokens"],
                      u["completion_tokens_details"]["reasoning_tokens"],
                      t["prompt_n"], t["cache_n"], t["predicted_n"])
            require(all(type(x) is int for x in counts) and
                    counts == (tokens, 128, tokens+128, tokens-1, 0, 1, tokens-1, 128)
                    and row["finish"] == "length" and sha(row["sha256"]),
                    f"{where} bad usage, cache or digest for client {i}")
            answers[n, r, i] = (u, row["sha256"])
    require(seen == expected, f"{path.name} incomplete series")
    return answers


def stable(run, tag):
    control = {}
    for (_, _, i), value in run.items():
        require(control.setdefault(i, value) == value, f"{tag} unstable usage or SHA for client {i}")
    require(len(run) == 75 and set(control) == set(range(8)), f"{tag} incomplete control")
    return control


def compare(run, control):
    different = Counter()
    by_n = Counter()
    for (n, _, i), (usage, digest) in run.items():
        require(usage == control[i][0], f"incomparable usage for client {i}")
        by_n[n] += int(digest == control[i][1])
        if digest != control[i][1]:
            different[i] += 1
    return dict(total=len(run), matches=sum(by_n.values()), matches_by_n=dict(sorted(by_n.items())),
                changed_by_client=dict(sorted(different.items())))


def fields(line, prefix, where, pattern="[0-9]+"):
    result = {}
    for pair in line[len(prefix):].split():
        key, _, value = pair.partition("=")
        require(key and key not in result and re.fullmatch(pattern, value), f"{where} malformed counter")
        result[key] = int(value)
    return result


def parse_place_caps(raw, tag):
    require(isinstance(raw, str) and re.fullmatch(r"[1-9][0-9]*(?:,[1-9][0-9]*){3}", raw),
            f"{tag} invalid DS4_MI50_PLACE_CAP17_MIB")
    caps = [int(part) for part in raw.split(",")]
    require(all(0 < v <= 65536 for v in caps), f"{tag} out-of-range DS4_MI50_PLACE_CAP17_MIB")
    return caps


def memory(root, tag, profile):
    reserve = profile.get("reserve_mib", 600)
    require(type(reserve) is int and reserve >= 0, f"{tag} bad reserve")
    flags = profile["changes_from_perf16e"]
    require(isinstance(flags, dict) and sha(profile["binary_sha256"]) and sha(profile["source_package_sha256"]),
            f"{tag} invalid profile")
    place_caps_mib = (parse_place_caps(flags["DS4_MI50_PLACE_CAP17_MIB"], tag)
                      if "DS4_MI50_PLACE_CAP17_MIB" in flags else None)
    cards, extras, sources = None, {}, []
    for suffix in ("short-counters", "counters", "stop-counters", "placement"):
        path = root / f"{tag}-{suffix}.log"
        if not path.exists():
            continue
        place, ready, placecap, info = {}, {}, {}, {}
        if suffix == "placement":
            require(re.fullmatch(r"ds4: placement hash [0-9a-f]{16}\n?", path.read_text(encoding="utf-8")),
                    f"{path.name} expected one placement hash")
        for no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            where = f"{path.name}:{no}"
            line = raw.strip()
            for phase, target in (("place", place), ("ready", ready)):
                prefix = "ds4 mem17 phase=" + phase
                if line.startswith(prefix):
                    row = fields(line, prefix, where)
                    g = row["gpu"]
                    require(g in range(4) and g not in target, f"{where} invalid GPU")
                    target[g] = row
            if line.startswith("ds4 placecap17"):
                require(place_caps_mib is not None, f"{where} unexpected placecap17 without profile flag")
                require(line.startswith("ds4 placecap17 "), f"{where} malformed placecap17")
                row = fields(line, "ds4 placecap17", where, "0|[1-9][0-9]*")
                require(set(row) == {"group", "gpu", "available", "cap", "effective"},
                        f"{where} invalid placecap17 fields")
                g = row["gpu"]
                require(g in range(4) and row["group"] == g and g not in placecap,
                        f"{where} invalid placecap17 GPU or group")
                placecap[g] = row
            elif line.startswith("ds4: placement hash"):
                m = re.fullmatch(r"ds4: placement hash ([0-9a-f]{16})", line)
                require(m and "placement_hash" not in info, f"{where} bad placement hash")
                info["placement_hash"] = m[1]
            elif line.startswith("ds4 loadphases17 phase=gpu_begin lane="):
                m = re.match(r"ds4 loadphases17 phase=gpu_begin lane=(cpu_all|gpu_all) payload=(\d+) ", line)
                require(m and m[1] not in info, f"{where} invalid payload")
                info[m[1]] = int(m[2])
            elif line.startswith("ds4 egwarm17 "):
                if line in ("ds4 egwarm17 load_fallback=1", "ds4 egwarm17 save_fallback=1"):
                    mode = line.split()[2].split("_")[0]
                    require(mode not in info, f"{where} repeated warm counter")
                    info[mode] = dict(ok=0, fallback=True)
                    continue
                m = re.fullmatch(r"ds4 egwarm17 (load|save)=([01]) rows=(\d+)(?: cached=(\d+))? ms=\d+(?:\.\d+)?", line)
                require(m and m[1] not in info, f"{where} invalid warm counter")
                mode, ok, rows = m[1], int(m[2]), int(m[3])
                require(0 <= rows <= 3532044 and bool(m[4]) == (mode == "save")
                        and (rows > 0 if ok else mode == "save" or rows == 0), f"{where} bad warm rows")
                info[mode] = dict(ok=ok, rows=rows)
                if mode == "save":
                    require(rows == min(int(m[4]), 3532044), f"{where} inconsistent saved rows")
                    info[mode]["cached"] = int(m[4])
        for key, value in info.items():
            require(extras.setdefault(key, value) == value, f"{path.name} conflicting {key}")
        if not place and not ready and not placecap:
            continue  # Some stop logs contain only the final counters.
        require(set(place) == set(ready) == set(range(4)), f"{path.name} incomplete memory series")
        if place_caps_mib is not None:
            require(set(placecap) == set(range(4)), f"{path.name} incomplete placecap17 series")
        current = []
        for g in range(4):
            p, q = place[g], ready[g]
            require(p["reserve"] == reserve*MIB and 0 < p["budget"] == p["free"]-p["reserve"]
                    and p["free"] <= p["total"] == q["total"] and 0 < q["free"] <= q["total"]
                    and q["layers"] == 10 and q["seq"] == 8 and q["cpu"]+q["resident"] == 3840,
                    f"{path.name} GPU{g} inconsistent budget or allocation")
            effective = p["budget"]
            if place_caps_mib is not None:
                c = placecap[g]
                require(c["cap"] == place_caps_mib[g]*MIB and c["available"] == p["budget"]
                        and c["effective"] == min(c["available"], c["cap"]),
                        f"{path.name} GPU{g} inconsistent placecap17")
                effective = c["effective"]
            require(0 < q["experts"] <= effective and q["experts"] <= EXPERT_BYTES[g],
                    f"{path.name} GPU{g} inconsistent budget or allocation")
            card = dict(place=p, ready=q, slack=effective-q["experts"],
                        cpu_bytes=EXPERT_BYTES[g]-q["experts"])
            if place_caps_mib is not None:
                card.update(placecap=placecap[g], effective_budget=effective,
                            card_limited=placecap[g]["available"] < placecap[g]["cap"])
            current.append(card)
        require(cards is None or cards == current, f"{path.name} conflicting startup")
        cards = current
        sources.append(path.name)
    require(cards, f"{tag} no placement counters")
    require("load" not in extras and "save" not in extras or flags.get("DS4_MI50_EGWARM17") == "1",
            f"{tag} warm counters without profile flag")
    gpu = sum(c["ready"]["experts"] for c in cards)
    cpu = sum(c["cpu_bytes"] for c in cards)
    require(extras.get("gpu_all", gpu) == gpu and extras.get("cpu_all", cpu) == cpu,
            f"{tag} payload and ready counters disagree")
    result = dict(reserve_mib=reserve, cards=cards, gpu_bytes=gpu, cpu_bytes=cpu, sources=sources,
                  binary_sha256=profile["binary_sha256"], source_package_sha256=profile["source_package_sha256"],
                  requested_hash="DS4_PLACE_HASH" in flags, warm_requested=flags.get("DS4_MI50_EGWARM17") == "1",
                  **extras)
    if place_caps_mib is not None:
        limited = [g for g, c in enumerate(cards) if c["card_limited"]]
        result.update(place_caps_mib=place_caps_mib, card_limited=bool(limited), card_limited_gpus=limited)
    return result


def report(root, tags=()):
    tags = list(dict.fromkeys(["p17j", "p17k", *tags]))
    profiles = json.loads((root/"profiles.json").read_text(encoding="utf-8"))
    runs, controls, setups = {}, {}, {}
    for tag in tags:
        require(re.fullmatch(r"p17[a-z0-9]+", tag) and tag in profiles, f"unknown tag {tag}")
        runs[tag] = read_run(root/f"{tag}-decode.jsonl")
        controls[tag] = stable(runs[tag], tag)
        setups[tag] = memory(root, tag, profiles[tag])
        setups[tag]["sha_by_client"] = [controls[tag][i][1] for i in range(8)]
    pairs = []
    for a, b in combinations(tags, 2):
        x, y = setups[a], setups[b]
        p, q = (profiles[t]["changes_from_perf16e"] for t in (a, b))
        flags = {k: [p.get(k), q.get(k)] for k in sorted(p.keys() | q.keys()) if p.get(k) != q.get(k)}
        deltas = []
        for u, v in zip(x["cards"], y["cards"]):
            d = {k: v["place"][k]-u["place"][k] for k in ("free", "budget", "reserve")}
            d.update({k: v["ready"][k]-u["ready"][k] for k in ("experts", "cpu", "resident")})
            d["ready_free"] = v["ready"]["free"]-u["ready"]["free"]
            if "placecap" in u or "placecap" in v:
                d["effective_budget"] = (v.get("effective_budget", v["place"]["budget"]) -
                                         u.get("effective_budget", u["place"]["budget"]))
            d["ready_components"] = {k: v["ready"][k]-u["ready"][k]
                                     for k in ("weights", "caches", "scratch", "src", "remote",
                                               "short", "own", "ring", "tail")
                                     if k in u["ready"] and k in v["ready"]}
            deltas.append(d)
        same = None
        if "placement_hash" in x and "placement_hash" in y:
            same = x["placement_hash"] == y["placement_hash"]
            require(not same or all(not d["resident"] and not d["experts"] for d in deltas),
                    f"{a} {b} identical placement hash with inconsistent allocation")
        pairs.append(dict(before=a, after=b, flags=flags, deltas=deltas, same_placement_hash=same,
                          same_binary=profiles[a]["binary_sha256"] == profiles[b]["binary_sha256"],
                          same_source=profiles[a]["source_package_sha256"] == profiles[b]["source_package_sha256"],
                          **compare(runs[b], controls[a])))
    drift = {}
    for tag in tags:
        path = root/f"{tag}-drift.jsonl"
        if tag != "p17k" and not path.exists():
            continue
        run = read_run(path, drift=True)
        checks = {name: compare(run, control) for name, control in controls.items()}
        groups = []
        for r, ids in enumerate(PERM):
            matched = {name: [i for i in ids if run[len(ids), r, i][1] == control[i][1]]
                       for name, control in controls.items()}
            groups.append(dict(repeat=r, ids=ids, matched=matched))
        drift[tag] = dict(checks=checks, groups=groups)
    return dict(setups=setups, pairs=pairs, drift=drift)


def table(out):
    def activity(item):
        if not item:
            return "-"
        return "fallback" if item.get("fallback") else f"{item['ok']}/{item['rows']}"

    def changes(pair):
        return ", ".join(f"{i} ({n})" for i, n in pair["changed_by_client"].items()) or "-"

    has_caps = any("place_caps_mib" in s for s in out["setups"].values())
    if has_caps:
        print("| Run | Reserve MiB | Place cap MiB | Card limited | Resident GPU0..3 | CPU expert bytes | Placement hash | Warm load ok/rows | Warm save ok/rows |")
        print("|---|---:|---|---|---|---:|---|---|---|")
    else:
        print("| Run | Reserve MiB | Resident GPU0..3 | CPU expert bytes | Placement hash | Warm load ok/rows | Warm save ok/rows |")
        print("|---|---:|---|---:|---|---|---|")
    for tag, s in out["setups"].items():
        resident = " ".join(str(c["ready"]["resident"]) for c in s["cards"])
        mark = s.get("placement_hash", "unobserved" if s["requested_hash"] else "-")
        if has_caps:
            caps_text = ",".join(map(str, s["place_caps_mib"])) if "place_caps_mib" in s else "-"
            if "place_caps_mib" not in s:
                limited = "-"
            elif s["card_limited_gpus"]:
                limited = "yes (" + ",".join(map(str, s["card_limited_gpus"])) + ")"
            else:
                limited = "no"
            print(f"| {tag} | {s['reserve_mib']} | {caps_text} | {limited} | {resident} | {s['cpu_bytes']} | {mark} | "
                  f"{activity(s.get('load'))} | {activity(s.get('save'))} |")
        else:
            print(f"| {tag} | {s['reserve_mib']} | {resident} | {s['cpu_bytes']} | {mark} | "
                  f"{activity(s.get('load'))} | {activity(s.get('save'))} |")
    if has_caps:
        print("\n| Run | GPU | Free before B | Available B | Cap B | Effective B | Card limited | Experts B | Slack B | Free ready B | CPU experts |")
        print("|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|")
    else:
        print("\n| Run | GPU | Free before B | Budget B | Experts B | Slack B | Free ready B | CPU experts |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for tag, s in out["setups"].items():
        for g, c in enumerate(s["cards"]):
            p, q = c["place"], c["ready"]
            if has_caps:
                cap_text = str(c["placecap"]["cap"]) if "placecap" in c else "-"
                eff = c.get("effective_budget", p["budget"])
                card_lim = "-" if "placecap" not in c else ("yes" if c["card_limited"] else "no")
                print(f"| {tag} | {g} | {p['free']} | {p['budget']} | {cap_text} | {eff} | {card_lim} | "
                      f"{q['experts']} | {c['slack']} | {q['free']} | {q['cpu']} |")
            else:
                print(f"| {tag} | {g} | {p['free']} | {p['budget']} | {q['experts']} | {c['slack']} | "
                      f"{q['free']} | {q['cpu']} |")
    print("\n| Pair | SHA matches | Matches N=1/2/4/8 | Changed client (rows) | Same binary | Flag changes |")
    print("|---|---:|---|---|---|---|")
    for p in out["pairs"]:
        counts = " ".join(str(p["matches_by_n"][n]) for n in LEVELS)
        print(f"| {p['before']} -> {p['after']} | {p['matches']}/75 | {counts} | {changes(p)} | "
              f"{p['same_binary']} | {len(p['flags'])} |")
    print("\n| Pair | Flag | Before | After |")
    print("|---|---|---|---|")
    for p in out["pairs"]:
        for k, (a, b) in p["flags"].items():
            print(f"| {p['before']} -> {p['after']} | `{k}` | {a if a is not None else '-'} | "
                  f"{b if b is not None else '-'} |")
    for tag, d in out["drift"].items():
        print(f"\n| {tag} drift | IDs | " + " | ".join(d["checks"]) + " |")
        print("|---|---|" + "---:|"*len(d["checks"]))
        for g in d["groups"]:
            cells = " | ".join(f"{len(v)}/{len(g['ids'])}" for v in g["matched"].values())
            print(f"| {g['repeat']} | {' '.join(map(str, g['ids']))} | {cells} |")
        print("| Total | | " + " | ".join(f"{c['matches']}/{c['total']}" for c in d["checks"].values()) + " |")
    print("\nMatching counts alone cannot identify the expert set or explain output changes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("tags", nargs="*", help="additional complete profiles")
    args = parser.parse_args()
    try:
        result = report(args.root, args.tags)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    if args.table:
        table(result)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
