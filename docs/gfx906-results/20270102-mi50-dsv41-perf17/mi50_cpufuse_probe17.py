#!/usr/bin/env python3
"""Rebuild the exact CPU_FUSE17 server microprobe without shipping kernel copies.

python3 mi50_cpufuse_probe17.py --root /path/to/strata-gfx906 --out cpufuse17s.cpp
g++ -O3 -march=native -pthread -std=c++17 cpufuse17s.cpp -o cpufuse17s

The adjacent .inc contains only the harness, variant and source references.
Each @source gives an engine-relative path, 1-based inclusive line range and
SHA-256 prefix. The final full digest is checked before emitting any bytes.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve()
EXPECTED = "cae35c97a835775385dabef4d3d14255f321bba87a551adf90a7df02252b2b9e"


def read_lines(path):
    # Universal newlines normalize CRLF checkouts. Preserve final LF and spaces.
    return path.read_text(encoding="utf-8").splitlines(keepends=True)


def fragment(lines, span, digest, name):
    first, last = map(int, span.split("-"))
    count = last - first + 1

    def match(i):
        text = "".join(lines[i:i+count])
        return text if sha256(text.encode()).hexdigest().startswith(digest) else None

    text = match(first-1)
    if text is not None:
        return text
    # Changes outside the selected code may have shifted its line numbers.
    for i in range(len(lines)-count+1):
        text = match(i)
        if text is not None:
            return text
    raise ValueError(f"source fragment changed or missing: engine/{name} lines {span}")


def build(root):
    cache = {}
    chunks = []
    for line in read_lines(HERE.with_suffix(".inc")):
        if not line.startswith("// @source "):
            chunks.append(line)
            continue
        _, _, name, span, digest = line.split()
        if name not in cache:
            cache[name] = read_lines(root / "engine" / name)
        chunks.append(fragment(cache[name], span, digest, name))
    data = "".join(chunks).encode("utf-8")
    actual = sha256(data).hexdigest()
    if actual != EXPECTED:
        raise ValueError(f"probe SHA-256 mismatch: got {actual}, expected {EXPECTED}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, help="checkout root (default: infer from script or cwd)")
    parser.add_argument("--out", type=Path, help="output .cpp (default: binary stdout)")
    args = parser.parse_args()
    root = args.root or next((p for p in (*HERE.parents, Path.cwd())
                             if (p / "engine/src/dsv41_mi50").is_dir()), None)
    if root is None:
        parser.error("could not locate checkout, supply --root")
    try:
        data = build(root)
        if args.out is None:
            sys.stdout.buffer.write(data)
        elif not args.out.exists() or args.out.read_bytes() != data:
            # Only create a new file. Never overwrite a divergent source.
            with args.out.open("xb") as dest:
                dest.write(data)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
