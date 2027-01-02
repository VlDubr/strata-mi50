#!/usr/bin/env python3
"""Supply synthetic text and a separate stress trace to mi50_engram_trace17.cpp.

Run under Linux with the deployed tokenizer on PYTHONPATH. Pipe stdout to
the probe, which takes PATH/engram.bin followed by payload limits in MiB.
Metadata and content hashes go to stderr. No service endpoint is called.

    python3 -B tools/mi50_engram_trace17.py /path/to/pack/tokenizer 2>frames.jsonl |
        /tmp/trace17 /path/to/pack/engram.bin 512 2048 4096 > replay.jsonl
"""
import argparse
import array
import hashlib
import json
from pathlib import Path
import random
import struct
import sys

if __package__:
    from .mi50_engram_long17 import document
else:
    from mi50_engram_long17 import document


def load(directory):
    from strata_tokenizer import Tokenizer

    def read(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    vocab = read("vocab.json")
    tokens = [None] * len(vocab)
    for word, idx in vocab.items():
        if type(idx) is not int or not 0 <= idx < len(tokens) or tokens[idx] is not None:
            raise ValueError("invalid vocabulary")
        tokens[idx] = word
    desc = read("tokenizer.json")
    return Tokenizer(tokens, (directory / "merges.txt").read_text(encoding="utf-8").split("\n"),
                     read("token_type.json"), desc["pre"], desc["special_ids"])


def logs(tokenizer, size, seed, prefix):
    def encode(text):
        chat = "<｜begin▁of▁sentence｜><｜User｜>" + text + "<｜Assistant｜></think>"
        return tokenizer.encode(chat, parse_special=True)

    text, _, info = document(lambda t: len(encode(t)), size, seed, prefix)
    ids = encode(text)
    if len(ids) != size:
        raise ValueError("token count changed")
    return ids, dict(source="field_logs", size=size, seed=seed, prefix=prefix, body_hash=info["body_hash"])


def frames(tokenizer, extra=5):
    yield logs(tokenizer, 131072, 41, 0)
    first = logs(tokenizer, 262040, 41, 0)
    yield first
    yield logs(tokenizer, 262040, 41, 1)
    for number in range(extra):
        yield logs(tokenizer, 262040, 42 + number, 0)
    yield first
    yield None, {"reset": "snapshot"}
    yield first
    yield None, {"reset": "empty"}

    # Independent random token IDs stress capacity. They do not model prose
    # or the distribution of production traffic.
    def stress(seed):
        rng = random.Random(seed)
        return [rng.randrange(1000, 100000) for _ in range(262040)], dict(
            source="uniform_ids", size=262040, seed=seed)

    left, right = stress(1214), stress(5417)
    yield left
    yield right
    yield left
    yield right
    yield None, {"reset": "snapshot"}
    yield right


def emit(sequence, binary, meta):
    for index, (ids, info) in enumerate(sequence):
        if ids is None:
            size = {"snapshot": 0xFFFFFFFF, "empty": 0xFFFFFFFE}[info["reset"]]
            binary.write(struct.pack("<I", size))
        else:
            if len(ids) != info["size"] or not 0 < len(ids) <= 262144:
                raise ValueError("frame length")
            packed = array.array("I", ids)
            if packed.itemsize != 4:
                raise ValueError("need 32-bit unsigned int")
            if sys.byteorder == "big":
                packed.byteswap()
            binary.write(struct.pack("<I", len(ids)))
            binary.write(packed.tobytes())
            info = dict(info, token_hash=hashlib.sha256(packed.tobytes()).hexdigest())
        print(json.dumps(dict(info, index=index)), file=meta, flush=True)
    binary.write(struct.pack("<I", 0))
    binary.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--extra", type=int, default=5, choices=range(16))
    opts = parser.parse_args()
    emit(frames(load(opts.tokenizer), opts.extra), sys.stdout.buffer, sys.stderr)
