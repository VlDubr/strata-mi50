#!/usr/bin/env python3
"""Build a public code and documentation corpus (up to 12 MiB) for trace17.

Use `pack` on a public revision. Its filters cannot identify all private data.
`emit` tokenizes a tar/json bundle (file or stdin) with local `strata_tokenizer`
and writes little-endian frames for `tools/mi50_engram_trace17.cpp`.
Metadata on stderr is hash-only (no text or paths). No network calls.
"""
import argparse, array, hashlib, io, json, re, struct, subprocess, sys, tarfile
from contextlib import nullcontext
from pathlib import Path

DOC_TOKENS, MAX_DOCUMENTS, MAX_FRAMES = 262040, 24, 64
MAX_CORPUS_BYTES, MAX_FILE_BYTES, MAX_BUNDLE_BYTES = 12 << 20, 256 << 10, 24 << 20
CHAT_OPEN, CHAT_CLOSE = "<｜begin▁of▁sentence｜><｜User｜>", "<｜Assistant｜></think>"
ALLOW_ROOTS = ("docs/", "engine/include/", "engine/src/", "terminal/serve/",
               "terminal/strata_cli/", "terminal/strata_control/", "terminal/tools/", "tools/")
SKIP_PARTS = frozenset({"bench-results", "gfx906-results", "history", "media", "terminal-previews",
                        "lang", "tables", "third_party", "data", "fixtures", "results", "logs", "evidence"})
ALLOW_EXT = frozenset({".md", ".rst", ".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".py", ".cmake"})
DENY_NAME_RE = re.compile(
    r"(secret|passwd|password|credential|private|id_rsa|api[-_]?key|media_kit|"
    r"supporters|community_benchmarks|\.env|\.pem|\.key|\.p12|\.pfx)", re.I)
DENY_CONTENT_RE = re.compile(
    rb"(-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    rb"sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,}|"
    rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|"
    rb"C:\\Users\\|/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/)")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")

def _check_traversal(raw):
    s = raw if isinstance(raw, str) else raw.decode("latin1")
    if "\x00" in s or "\\" in s or s.startswith("/") or "//" in s or ".." in s.split("/"):
        raise ValueError("unsafe path")

def safe_path(raw):
    if isinstance(raw, str):
        try: raw = raw.encode("ascii")
        except UnicodeEncodeError: return None
    if not raw or not all(0x21 <= b <= 0x7E for b in raw):
        return None
    path = raw.decode("ascii")
    if "\\" in path or ":" in path or path.startswith("/") or path.endswith("/") or "//" in path:
        return None
    parts = path.split("/")
    if any(p in ("", ".", "..") or p.startswith(".") for p in parts):
        return None
    if not path.startswith(ALLOW_ROOTS) or any(p in SKIP_PARTS for p in parts) or DENY_NAME_RE.search(path):
        return None
    ext = ("." + parts[-1].rsplit(".", 1)[1].lower()) if "." in parts[-1] else ""
    return path if ext in ALLOW_EXT else None

def safe_content(data):
    if not data or len(data) > MAX_FILE_BYTES or b"\x00" in data or DENY_CONTENT_RE.search(data):
        return None
    try: return data.decode("utf-8")
    except UnicodeDecodeError: return None

def _corpus_hash(items):
    h = hashlib.sha256()
    for path, data in items:
        h.update(path.encode("ascii") + b"\0" + struct.pack("<Q", len(data)) + data)
    return h.hexdigest()

def select_items(entries, max_bytes=MAX_CORPUS_BYTES):
    if not 1 <= max_bytes <= MAX_CORPUS_BYTES:
        raise ValueError("invalid max_bytes")
    by_path = {}
    for raw_path, data in entries:
        _check_traversal(raw_path)
        path = safe_path(raw_path)
        if path is None:
            continue
        if path in by_path:
            raise ValueError("duplicate path")
        if safe_content(data) is not None:
            by_path[path] = data
    picked, total = [], 0
    for path in sorted(by_path):
        data = by_path[path]
        if total + len(data) > max_bytes:
            break
        picked.append((path, data))
        total += len(data)
    if not picked:
        raise ValueError("no eligible corpus files")
    return picked, _corpus_hash(picked), total

def _git(repo, *args, stdin_bytes=None):
    proc = subprocess.run(["git", "-C", str(repo), *args], input=stdin_bytes,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"git {args[0]} failed")
    return proc.stdout

def pack_git(repo, rev, max_bytes=MAX_CORPUS_BYTES):
    if not rev or rev.startswith("-") or not 1 <= max_bytes <= MAX_CORPUS_BYTES:
        raise ValueError("invalid revision or max_bytes")
    commit = _git(repo, "rev-parse", "--verify", f"{rev}^{{commit}}").decode("ascii").strip()
    if not SHA_RE.fullmatch(commit):
        raise ValueError("invalid commit sha")
    candidates = {}
    for rec in _git(repo, "ls-tree", "-r", "-l", "-z", commit).split(b"\0"):
        if not rec:
            continue
        meta, raw_path = rec.split(b"\t", 1)
        mode, typ, blob, size_s = meta.decode("ascii").split()
        if mode not in ("100644", "100755") or typ != "blob" or not 0 < int(size_s) <= MAX_FILE_BYTES:
            continue
        path = safe_path(raw_path)
        if path is not None:
            if path in candidates:
                raise ValueError("duplicate tree path")
            candidates[path] = blob
    ordered, picked, total, stop = sorted(candidates.items()), [], 0, False
    for offset in range(0, len(ordered), 256):
        batch = ordered[offset:offset + 256]
        raw = _git(repo, "cat-file", "--batch",
                   stdin_bytes="".join(f"{blob}\n" for _, blob in batch).encode("ascii"))
        pos = 0
        for path, _ in batch:
            nl = raw.index(b"\n", pos)
            parts = raw[pos:nl].decode("ascii").split()
            if len(parts) != 3 or parts[1] != "blob":
                raise RuntimeError("unexpected git blob response")
            n = int(parts[2])
            body, pos = raw[nl + 1:nl + 1 + n], nl + 1 + n + 1
            if safe_content(body) is None:
                continue
            if total + len(body) > max_bytes:
                stop = True
                break
            picked.append((path, body))
            total += len(body)
        if stop:
            break
    if not picked:
        raise ValueError("no eligible corpus files")
    return commit, picked, _corpus_hash(picked), total

def write_tar(items, out):
    with tarfile.open(fileobj=out, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for path, data in items:
            ti = tarfile.TarInfo(name=path)
            ti.size, ti.mode, ti.uid, ti.gid, ti.mtime = len(data), 0o644, 0, 0, 0
            ti.uname, ti.gname, ti.type = "", "", tarfile.REGTYPE
            tf.addfile(ti, io.BytesIO(data))

def write_json(commit, items, out):
    obj = {"format": "mi50_engram_corpus17", "version": 1, "commit": commit,
           "files": [{"path": p, "text": d.decode("utf-8")} for p, d in items]}
    out.write(json.dumps(obj, ensure_ascii=True, separators=(",", ":")).encode("ascii"))

def load_bundle(stream, max_bytes=MAX_CORPUS_BYTES):
    wrapped = not hasattr(stream, "peek")
    buf = io.BufferedReader(stream) if wrapped else stream
    try:
        head = buf.peek(1)[:1]
        if not head:
            raise ValueError("empty bundle")
        commit, entries = None, []
        if head == b"{":
            raw = buf.read(MAX_BUNDLE_BYTES + 1)
            if len(raw) > MAX_BUNDLE_BYTES:
                raise ValueError("bundle too large")
            obj = json.loads(raw.decode("utf-8"))
            if not isinstance(obj, dict) or type(obj.get("version")) is not int or obj["version"] != 1 or obj.get("format") != "mi50_engram_corpus17" or not isinstance(obj.get("files"), list):
                raise ValueError("invalid json bundle")
            if isinstance(obj.get("commit"), str) and SHA_RE.fullmatch(obj["commit"]):
                commit = obj["commit"]
            for it in obj["files"]:
                if not isinstance(it, dict) or not isinstance(it.get("path"), str) or not isinstance(it.get("text"), str):
                    raise ValueError("invalid file entry")
                entries.append((it["path"], it["text"].encode("utf-8")))
        else:
            buffered = 0
            with tarfile.open(fileobj=buf, mode="r|") as tf:
                for m in tf:
                    _check_traversal(m.name)
                    if not m.isreg() or safe_path(m.name) is None or not 0 < m.size <= MAX_FILE_BYTES:
                        continue
                    f = tf.extractfile(m)
                    data = f.read(MAX_FILE_BYTES + 1) if f is not None else b""
                    if len(data) != m.size or (buffered := buffered + len(data)) > MAX_BUNDLE_BYTES:
                        raise ValueError("invalid or oversized archive")
                    entries.append((m.name, data))
    finally:
        if wrapped:
            buf.detach()
    picked, digest, total = select_items(entries, max_bytes=max_bytes)
    return picked, digest, total, commit

def load_tokenizer(directory):
    if __package__:
        from .mi50_engram_trace17 import load
    else:
        from mi50_engram_trace17 import load
    return load(directory)


def _check_ids(ids):
    if not isinstance(ids, list) or any(type(t) is not int or not 0 <= t < (1 << 31) for t in ids):
        raise ValueError("invalid token ids")
    return ids

def _le_bytes(ids):
    packed = ids if isinstance(ids, array.array) and ids.typecode == "I" else array.array("I", ids)
    if packed.itemsize != 4:
        raise ValueError("need 32-bit unsigned int")
    if sys.byteorder == "big":
        packed = array.array("I", packed); packed.byteswap()
    return packed.tobytes()

def equal_headers(tokenizer):
    p0 = p1 = 0
    for _ in range(17):
        h0 = _check_ids(tokenizer.encode(f"{CHAT_OPEN}North corpus{' x' * p0}.\n", parse_special=True))
        h1 = _check_ids(tokenizer.encode(f"{CHAT_OPEN}South corpus{' x' * p1}.\n", parse_special=True))
        if len(h0) == len(h1): break
        p0, p1 = (p0 + 1, p1) if len(h0) < len(h1) else (p0, p1 + 1)
    else:
        raise ValueError("could not equalize headers")
    if not h0 or h0 == h1:
        raise ValueError("distinct non-empty headers required")
    return h0, h1, _check_ids(tokenizer.encode(CHAT_CLOSE, parse_special=True))

def build_frames(tokenizer, items, *, documents=None, size=DOC_TOKENS,
                 corpus_hash="", corpus_bytes=0, commit=None, cycle=False):
    if not 0 < size <= 262144 or (documents is not None and not 1 <= documents <= MAX_DOCUMENTS):
        raise ValueError("invalid size or documents")
    h0, h1, tail = equal_headers(tokenizer)
    body_len = size - len(h0) - len(tail)
    if body_len <= 0:
        raise ValueError("frame too small")
    cap, buf, bodies = (MAX_DOCUMENTS if documents is None else documents), array.array("I"), []
    for _, data in items:
        buf.extend(_check_ids(tokenizer.encode(data.decode("utf-8") + "\n", parse_special=False)))
        while len(buf) >= body_len and len(bodies) < cap:
            bodies.append(buf[:body_len]); del buf[:body_len]
        if len(bodies) >= cap: break
    if not bodies or (documents is not None and len(bodies) < documents):
        raise ValueError(f"corpus produced {len(bodies)} documents, need {documents or 1}")
    base = dict(source="repo_corpus", size=size, documents=len(bodies), corpus_hash=corpus_hash,
                corpus_files=len(items), corpus_bytes=corpus_bytes, **({"commit": commit} if commit else {}))
    def make(head, body, role, doc_idx, prefix):
        frame = array.array("I", head); frame.extend(body); frame.extend(tail)
        return frame, dict(base, role=role, doc=doc_idx, prefix=prefix,
                           body_hash=hashlib.sha256(_le_bytes(body)).hexdigest())
    seq = [make(h0, body, "document", i, 0) for i, body in enumerate(bodies)]
    repeat = [make(h1, body, "repeat", i, 1)
              for i, body in enumerate(bodies if cycle else bodies[:1])]
    last, meta = repeat[-1]
    return [*seq, *repeat, (None, {"reset": "snapshot"}), (last, dict(meta, role="warm_repeat"))]

def emit_frames(sequence, binary, meta):
    for index, (ids, info) in enumerate(sequence):
        if index >= MAX_FRAMES: raise ValueError("exceeds trace17 64-frame limit")
        if ids is None:
            binary.write(struct.pack("<I", {"snapshot": 0xFFFFFFFF, "empty": 0xFFFFFFFE}[info["reset"]]))
        else:
            if len(ids) != info["size"] or not 0 < len(ids) <= 262144: raise ValueError("frame length")
            raw = _le_bytes(ids)
            binary.write(struct.pack("<I", len(ids)) + raw)
            info = dict(info, token_hash=hashlib.sha256(raw).hexdigest())
        print(json.dumps(dict(info, index=index)), file=meta, flush=True)
    binary.write(struct.pack("<I", 0)); binary.flush()

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack"); p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--rev", required=True); p.add_argument("--out", required=True)
    p.add_argument("--format", choices=("tar", "json")); p.add_argument("--max-bytes", type=int, default=MAX_CORPUS_BYTES)
    e = sub.add_parser("emit"); e.add_argument("tokenizer", type=Path); e.add_argument("--corpus", default="-")
    e.add_argument("--cycle", action="store_true", help="repeat every document in order, then restore and repeat the last")
    e.add_argument("--documents", type=int, choices=range(1, MAX_DOCUMENTS + 1))
    e.add_argument("--max-bytes", type=int, default=MAX_CORPUS_BYTES); e.add_argument("--out", default="-")
    opts = parser.parse_args(argv)
    if opts.cmd == "pack":
        fmt = opts.format or ("json" if opts.out.endswith(".json") else "tar")
        commit, items, digest, total = pack_git(opts.repo, opts.rev, opts.max_bytes)
        with (nullcontext(sys.stdout.buffer) if opts.out == "-" else Path(opts.out).open("wb")) as out:
            write_json(commit, items, out) if fmt == "json" else write_tar(items, out); out.flush()
        print(json.dumps({"commit": commit, "format": fmt, "corpus_hash": digest,
                          "files": len(items), "bytes": total}), file=sys.stderr, flush=True)
    else:
        with (nullcontext(sys.stdin.buffer) if opts.corpus == "-" else Path(opts.corpus).open("rb")) as src:
            items, digest, total, commit = load_bundle(src, opts.max_bytes)
        seq = build_frames(load_tokenizer(opts.tokenizer), items, documents=opts.documents,
                           corpus_hash=digest, corpus_bytes=total, commit=commit, cycle=opts.cycle)
        with (nullcontext(sys.stdout.buffer) if opts.out == "-" else Path(opts.out).open("wb")) as dst:
            emit_frames(seq, dst, sys.stderr)

if __name__ == "__main__":
    main()
