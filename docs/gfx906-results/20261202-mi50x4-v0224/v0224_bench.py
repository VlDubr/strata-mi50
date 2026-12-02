#!/usr/bin/env python3
"""Benchmark and A/B harness for strata-gfx906 v0.2.24 on 4x MI50.
Modes:
  v0224_bench.py live <tag> [--vision] [--reps N]   -- benchmark currently running server
  v0224_bench.py ab <variants.json> [--reps N] [--keep]
"""
import base64, glob, hashlib, json, os, struct, subprocess, sys, time, urllib.request, zlib

HOME = os.path.expanduser("~")
CFG = f"{HOME}/strata-data/config/strata-unsloth-ud-q5_k_xl.json"
TUNED = f"{HOME}/strata-data/config/tuned.json"
OUT = f"{HOME}/strata-deploy/v0224-ab.jsonl"
RUN = f"{HOME}/strata-v0224-build/strata-merge/deploy/mi50/run.sh"
IMAGE = os.environ.get("BENCH_IMAGE", "strata-gfx906:0.2.24-mi50-vision")
URL = "http://127.0.0.1:8095"
KEY = open(f"{HOME}/strata-deploy/api_key").read().strip()
HDR = {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"}

DOC = ""
for p in sorted(glob.glob(f"{HOME}/strata-deploy/corpus/docs/*.md")):
    DOC += open(p, encoding="utf-8", errors="replace").read()
    if len(DOC) > 60_000:
        break
DOC = DOC[:60_000]

WORK = [
    ("chat", "Объясни простыми словами, чем TCP отличается от UDP, и приведи по два примера приложений для каждого.", 500),
    ("code", "Write a Python function that parses an ISO-8601 date string and returns the weekday name. Include tests.", 500),
    ("story", "Напиши короткий рассказ (примерно 300 слов) о роботе на маяке.", 500),
    ("long", DOC + "\n\nName the three main topics of these documents.", 200),
]


def make_png(w, h, rgb):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b""))


def test_vision():
    b64 = base64.b64encode(make_png(32, 32, (220, 20, 20))).decode()
    body = {"model": "x", "max_tokens": 64, "temperature": 0,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "What single color is this image? Answer in one word."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
            ]}]}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), HDR)
    with urllib.request.urlopen(req, timeout=180) as r:
        m = json.loads(r.read())["choices"][0]["message"]
    return (m.get("content") or m.get("reasoning_content") or "").strip()[:120]


def metric_rows():
    with urllib.request.urlopen(urllib.request.Request(URL + "/metrics", headers=HDR), timeout=30) as r:
        return json.loads(r.read()).get("requests", [])


def ask(prompt, max_tokens, prefix):
    t_send = time.time()
    body = {"model": "x", "max_tokens": max_tokens, "temperature": 0,
            "messages": [{"role": "user", "content": prefix + prompt}]}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), HDR)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        m = json.loads(r.read())["choices"][0]["message"]
    wall = time.time() - t0
    out = (m.get("reasoning_content") or "") + "\n---\n" + (m.get("content") or "")
    rows = [x for x in metric_rows() if (x.get("time") or 0) >= t_send - 2]
    last = max(rows, key=lambda x: x.get("time", 0)) if rows else {}
    pt = last.get("prompt_tokens") or 0
    pms = last.get("prompt_ms") or 0
    read = last.get("prompt_read")
    cached = last.get("reused") or 0
    newtok = read if read is not None else pt - cached
    real = round(newtok / (pms / 1000), 1) if pms and newtok else None
    da = last.get("drafts_accepted")
    do = last.get("drafts_offered")
    return {"dec": last.get("decode_tok_s"), "out": last.get("output_tokens"),
            "prompt": pt, "cached": cached, "prompt_read": read, "prompt_ms": pms,
            "prefill_real": real, "drafts": f"{da}/{do}", "wall_s": round(wall, 2),
            "hash": hashlib.sha256(out.encode()).hexdigest()[:10]}


def run_work(reps=2, unique_nonce=False):
    ask("Say OK.", 8, "[warm]\n")
    res = {}
    for name, prompt, mt in WORK:
        n = reps if name != "long" else 1
        rows = []
        for i in range(n):
            pfx = f"[bench-{name}-{i}-{time.time_ns()}]\n" if unique_nonce else f"[v0224-fixed-{name}-{i}]\n"
            rows.append(ask(prompt, mt, pfx))
        res[name] = rows
    s = {}
    for name, runs in res.items():
        decs = [r["dec"] or 0 for r in runs]
        s[name] = {"dec": round(sum(decs) / len(decs), 2), "min": min(decs), "max": max(decs),
                   "hash": [r["hash"] for r in runs], "drafts": runs[0]["drafts"],
                   "prompt_ms": runs[0].get("prompt_ms"), "cached": runs[0].get("cached"),
                   "prefill_real": runs[0].get("prefill_real")}
    s["mean3"] = round(sum(s[k]["dec"] for k in ("chat", "code", "story")) / 3, 2)
    return res, s


def configure(v):
    c = json.load(open(TUNED))
    args = c["args"]
    for k, val in v.get("args", {}).items():
        if k in args:
            i = args.index(k)
            if val is None:
                del args[i:i + 2]
            elif val == "":
                pass
            else:
                args[i + 1] = str(val)
        elif val is not None:
            args += [k] if val == "" else [k, str(val)]
    env = c.setdefault("env", {})
    for k, val in v.get("env", {}).items():
        if val is None:
            env.pop(k, None)
        else:
            env[k] = str(val)
    if "parallel" in v:
        c["parallel"] = v["parallel"]
    if "layer_split" in v:
        c["layer_split"] = v["layer_split"]
    json.dump(c, open(CFG, "w"), indent=1)


def restart():
    subprocess.run("docker stop -t 30 strata-mi50 >/dev/null 2>&1 || true; docker rm -f strata-mi50 >/dev/null 2>&1 || true",
                   shell=True)
    for _ in range(60):
        r = subprocess.run("docker inspect strata-mi50 >/dev/null 2>&1", shell=True)
        if r.returncode != 0:
            break
        time.sleep(2)
    e = dict(os.environ, IMAGE=IMAGE, NAME="strata-mi50", PORT="8095")
    r = subprocess.run(["sh", RUN], capture_output=True, env=e, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"run.sh failed: {r.stderr[-300:]}")
    t0 = time.time()
    while time.time() - t0 < 1200:
        try:
            with urllib.request.urlopen(URL + "/health", timeout=5) as resp:
                if json.loads(resp.read()).get("loaded"):
                    return round(time.time() - t0)
        except Exception:
            pass
        r2 = subprocess.run("docker ps --format '{{.Names}}' | grep -qx strata-mi50", shell=True)
        if r2.returncode != 0:
            raise RuntimeError("container exited before becoming healthy")
        time.sleep(3)
    raise RuntimeError("server did not come up")


def main():
    mode = sys.argv[1]
    reps = int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 2
    if mode == "live":
        tag = sys.argv[2]
        if "--vision" in sys.argv:
            print("VISION:", repr(test_vision()), flush=True)
        res, s = run_work(reps=reps, unique_nonce=("--nonce" in sys.argv))
        print("LIVE", tag, json.dumps(s, ensure_ascii=False), flush=True)
        rec = {"name": tag, "mode": "live", "time": time.strftime("%Y-%m-%d %H:%M:%S"), "summary": s, "results": res}
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    elif mode == "ab":
        variants = json.load(open(sys.argv[2]))
        base_hash = None
        try:
            for v in variants:
                rec = {"name": v["name"], "variant": v, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
                try:
                    configure(v)
                    rec["startup_s"] = restart()
                    res, s = run_work(reps=reps, unique_nonce=False)
                    hashes = {k: s[k]["hash"] for k in s if isinstance(s[k], dict)}
                    if base_hash is None:
                        base_hash = hashes
                    s["same_as_first"] = (hashes == base_hash)
                    rec["summary"] = s
                    rec["results"] = res
                    if v.get("capture_timing"):
                        logp = f"{HOME}/strata-data/logs/strata-unsloth-ud-q5_k_xl.log"
                        rec["timing_lines"] = [ln for ln in open(logp, errors="replace").read().splitlines()[-250:]
                                               if "prefill" in ln.lower() or "timing" in ln.lower() or "ms" in ln.lower() or "borrows" in ln.lower() or "keeps its own" in ln.lower()][-60:]
                    print(v["name"], json.dumps(s, ensure_ascii=False), flush=True)
                except Exception as e:
                    rec["error"] = repr(e)
                    print(v["name"], "ERROR", e, flush=True)
                    subprocess.run(f"docker logs --tail 60 strata-mi50 > {HOME}/strata-deploy/v0224-fail-{v['name']}.log 2>&1", shell=True)
                with open(OUT, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        finally:
            if "--keep" not in sys.argv:
                configure({})
                restart()
                print("restored tuned config", flush=True)

if __name__ == "__main__":
    main()
