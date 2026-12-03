#!/usr/bin/env python3
"""Real DFlash2 vs MTP A/B suite on 4x MI50 (ROCm 10, strata-gfx906:0.2.24-mi50-vision)."""
import glob, json, os, shutil, subprocess, sys, time
sys.path.insert(0, os.path.expanduser("~/strata-deploy"))
import v0224_bench as B

HOME = os.path.expanduser("~")
CFG = f"{HOME}/strata-data/config/strata-unsloth-ud-q5_k_xl.json"
TUNED = f"{HOME}/strata-data/config/tuned.json"
OUT = f"{HOME}/strata-deploy/v0224-dflash2-real.jsonl"
PACK = "/data/dflash2/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack"
PAR_SCRIPT = (f"{HOME}/strata-deploy/par_bench.py"
              if os.path.exists(f"{HOME}/strata-deploy/par_bench.py")
              else f"{HOME}/strata-v0219-build/strata-merge/docs/gfx906-results/20261123-mi50x4-v0219/par_bench.py")

DOC65 = ""
for p in sorted(glob.glob(f"{HOME}/strata-deploy/corpus/docs/*.md")):
    DOC65 += open(p, encoding="utf-8", errors="replace").read() + "\n"
DOC65 = (DOC65 * 4)[:220_000]

VARIANTS = [
    {"name": "df2_s6_c035", "spec": 6, "cap": None, "conf": 0.35},
    {"name": "df2_s6_c055", "spec": 6, "cap": None, "conf": 0.55},
    {"name": "df2_s6_c070", "spec": 6, "cap": None, "conf": 0.70},
    {"name": "df2_s8_c055", "spec": 8, "cap": 8, "conf": 0.55},
]


def configure_df2(v):
    c = json.load(open(TUNED))
    args = list(c["args"])
    def drop_flag(flag, takes_val=True):
        while flag in args:
            i = args.index(flag)
            del args[i:i + (2 if takes_val else 1)]
    drop_flag("--pipeline-windows", True)
    drop_flag("--batch-mtp", False)
    drop_flag("--mtp", True)
    drop_flag("--mtp-q4", True)
    drop_flag("--spec-min-p", True)
    drop_flag("--spec", True)
    c["args"] = args
    c["drafting"] = "dflash2"
    uargs = ["--draft-model", PACK, "--spec", str(v["spec"]), "--draft-conf", str(v["conf"])]
    if v.get("cap"):
        uargs += ["--draft-cap", str(v["cap"])]
    c["user_args"] = uargs
    env = dict(c.get("env") or {})
    env.pop("STRATA_PIPED_MTP", None)
    env.pop("STRATA_PW_WITH_BATCH", None)
    c["env"] = env
    json.dump(c, open(CFG, "w"), indent=1)


def run_par10():
    r = subprocess.run(["python3", PAR_SCRIPT, "10"], capture_output=True, text=True, timeout=300)
    for ln in reversed(r.stdout.strip().splitlines()):
        if ln.startswith("{"):
            return json.loads(ln)
    return {"error": (r.stderr or r.stdout)[-200:]}


def df2_log_lines():
    logp = f"{HOME}/strata-data/logs/strata-unsloth-ud-q5_k_xl.log"
    lines = open(logp, errors="replace").read().splitlines()[-180:]
    return [ln for ln in lines if any(k in ln.lower() for k in ("dflash2", "drafter", "engine started", "borrows", "keeps its own", "vram free", "resident experts"))][-18:]


try:
    for v in VARIANTS:
        rec = {"name": v["name"], "variant": v, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        try:
            configure_df2(v)
            rec["startup_s"] = B.restart()
            logs = df2_log_lines()
            rec["log_lines"] = logs
            df2_active = any("strata dflash2:" in ln.lower() for ln in logs)
            rec["df2_active"] = df2_active
            res, s = B.run_work(reps=2, unique_nonce=False)
            rec["solo"] = s
            rec["results"] = res
            rec["long65k"] = B.ask(DOC65 + "\n\nSummarize in 2 sentences.", 128, f"[df2r-65k-{v['name']}-{time.time_ns()}]\n")
            rec["par10"] = run_par10()
            print(v["name"], json.dumps({
                "df2_active": df2_active,
                "startup_s": rec["startup_s"],
                "mean3": s["mean3"],
                "chat": s["chat"]["dec"], "code": s["code"]["dec"], "story": s["story"]["dec"],
                "drafts_chat": s["chat"]["drafts"], "drafts_code": s["code"]["drafts"], "drafts_story": s["story"]["drafts"],
                "hashes": {k: s[k]["hash"] for k in ("chat", "code", "story", "long")},
                "long17k_pf": s["long"]["prefill_real"], "long17k_dec": s["long"]["dec"],
                "long65k_pf": rec["long65k"]["prefill_real"], "long65k_dec": rec["long65k"]["dec"],
                "par10_agg": rec["par10"].get("aggregate_tok_s"), "par10_wall": rec["par10"].get("wall_s"),
            }, ensure_ascii=False), flush=True)
        except Exception as e:
            rec["error"] = repr(e)
            print(v["name"], "ERROR", e, flush=True)
            subprocess.run(f"tail -n 60 {HOME}/strata-data/logs/strata-unsloth-ud-q5_k_xl.log > {HOME}/strata-deploy/df2r-fail-{v['name']}.log 2>&1", shell=True)
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
finally:
    if "--keep" not in sys.argv:
        shutil.copy2(TUNED, CFG)
        B.restart()
        print("restored MTP tuned.json", flush=True)
