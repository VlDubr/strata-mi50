#!/usr/bin/env python3
"""Time the installed encoder on three generated inputs. Run inside the server image."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import struct
import sys
import time

# The API image keeps the tokenizer in terminal/tools.
sys.path.insert(0, str(Path.cwd() / "tools"))
import strata_tokenizer as ST


def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()[:16]


def main(tokenizer, notes):
    vocab = json.loads((tokenizer / "vocab.json").read_text(encoding="utf-8"))
    labels = [None] * len(vocab)
    for name, i in vocab.items():
        labels[i] = name
    config = json.loads((tokenizer / "tokenizer.json").read_text(encoding="utf-8"))
    tok = ST.Tokenizer(labels, (tokenizer / "merges.txt").read_text(encoding="utf-8").split("\n"),
                       json.loads((tokenizer / "token_type.json").read_text(encoding="utf-8")),
                       config["pre"], config["special_ids"])
    print("tokenizer", config["pre"], hashlib.sha256(Path(ST.__file__).read_bytes()).hexdigest(), flush=True)
    sizes = [131072, 196608, 262040]
    inputs = ["<｜begin▁of▁sentence｜><｜User｜>" + (notes / f"notes-{n}.txt").read_text(encoding="utf-8")
              + "<｜Assistant｜></think>" for n in sizes]
    enc = ST.PromptEncoder(tok, keep=8)
    with ThreadPoolExecutor(3) as pool:
        for i in range(4):
            start = time.monotonic()
            result = list(pool.map(enc.encode, inputs))
            print(i, round(time.monotonic() - start, 4), list(map(len, result)), list(map(digest, result)),
                  len(enc.entries), enc.last_reused, flush=True)
            if list(map(len, result)) != sizes:
                raise ValueError("unexpected lengths")
    for tokens, text in zip(result, inputs):
        if tokens != tok.encode(text, parse_special=True):
            raise ValueError("incremental encoding differs from a full encode")
    print("direct matches", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
