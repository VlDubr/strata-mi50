#!/usr/bin/env python3
"""Round 3 runner: clean stack (no STRATA_PREFILL_TIMING), tests solo + 17.7K + 69.5K + 10-client + VRAM."""
import glob, hashlib, json, os, subprocess, sys, time, urllib.request
sys.path.insert(0, os.path.expanduser("~/strata-deploy"))
import v0224_bench as B

HOME = os.path.expanduser("~")
OUT = f"{HOME}/strata-deploy/v0224-r3.jsonl"
PAR_SCRIPT = (f"{HOME}/strata-deploy/par_bench.py"
              if os.path.exists(f"{HOME}/strata-deploy/par_bench.py")
              else f"{HOME}/strata-v0219-build/strata-merge/docs/gfx906-results/20261123-mi50x4-v0219/par_bench.py")

CLEAN_ENV = {
    "STRATA_PW_WITH_BATCH": "1",
    "STRATA_PIPED_MTP": "1",
    "STRATA_LFUSE": "1",
    "STRATA_SH_STREAM": "1",
    "STRATA_VERIFY_ASYNC_LAUNCH": "1",
    "STRATA_HIP_PROMPT_F16": "1",
    "STRATA_GDN_HEAD": "1",
    "STRATA_GDN_PP": "2",
    "STRATA_GDN_CONVL2": "2",
    "STRATA_GDN_NOY": "1",
    "STRATA_CVEC_FUSE": "1",
    "STRATA_TOPK_REG_MIN_BLOCKS": "4096",
    "STRATA_SPLIT_OWN": "1",
}

VARIANTS = [
    {"name": "r3_pf2048_par8", "args": {"--prefill": "2048"}, "parallel": 8, "env": dict(CLEAN_ENV)},
    {"name": "r3_pf2048_par8_batchopt", "args": {"--prefill": "2048"}, "parallel": 8,
     "env": {**CLEAN_ENV, "STRATA_PREFILL_PIPE": "1",
             "STRATA_BATCH_GDN_GROUPS": "1", "STRATA_QSA_SLOTS": "1",
             "STRATA_BATCH_ATTN_ROWS": "1", "STRATA_BATCH_SELF_COMMIT": "1"}},
    {"name": "r3_pf2048_par12", "args": {"--prefill": "2048"}, "parallel": 12, "env": dict(CLEAN_ENV)},
]

DOC65 = ""
for p in sorted(glob.glob(f"{HOME}/strata-deploy/corpus/docs/*.md")):
    DOC65 += open(p, encoding="utf-8", errors="replace").read() + "\n"
DOC65 = (DOC65 * 4)[:220_000]


def run_long65(tag):
    return B.ask(DOC65 + "\n\nSummarize in 2 sentences.", 128, f"[r3-65k-{tag}-{time.time_ns()}]\n")


def run_par10():
    r = subprocess.run(["python3", PAR_SCRIPT, "10"], capture_output=True, text=True, timeout=300)
    for ln in reversed(r.stdout.strip().splitlines()):
        if ln.startswith("{"):
            return json.loads(ln)
    return {"error": r.stderr[-200:] or r.stdout[-200:]}


def log_vram_summary():
    logp = f"{HOME}/strata-data/logs/strata-unsloth-ud-q5_k_xl.log"
    lines = open(logp, errors="replace").read().splitlines()[-120:]
    return [ln for ln in lines if any(k in ln for k in ("borrows", "keeps its own", "resident experts", "VRAM free", "slots (22.85", "slots (23."))][-12:]


for v in VARIANTS:
    rec = {"name": v["name"], "variant": v, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        B.configure(v)
        rec["startup_s"] = B.restart()
        rec["vram"] = log_vram_summary()
        res, s = B.run_work(reps=2, unique_nonce=False)
        rec["solo"] = s
        rec["long65k"] = run_long65(v["name"])
        rec["par10"] = run_par10()
        print(v["name"], json.dumps({
            "startup_s": rec["startup_s"],
            "mean3": s["mean3"],
            "chat": s["chat"]["dec"], "code": s["code"]["dec"], "story": s["story"]["dec"],
            "long17k_pf": s["long"]["prefill_real"], "long17k_dec": s["long"]["dec"],
            "long65k_pf": rec["long65k"]["prefill_real"], "long65k_dec": rec["long65k"]["dec"],
            "par10_agg": rec["par10"].get("aggregate_tok_s"),
            "par10_wall": rec["par10"].get("wall_s"),
            "vram": rec["vram"][-5:],
        }, ensure_ascii=False), flush=True)
    except Exception as e:
        rec["error"] = repr(e)
        print(v["name"], "ERROR", e, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
