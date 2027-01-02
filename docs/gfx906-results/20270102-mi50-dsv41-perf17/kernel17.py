#!/usr/bin/env python3
"""Check the H to I probe summaries from the archived text logs."""
import json
from pathlib import Path
import re
import struct

ROOT = Path(__file__).resolve().parent


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def replay():
    log = read("p17-outdq17-fail.log")
    for offset, d, ds, q, m, ms in [(5297, 0x238f, 9, 27, 0x0515, 6),
                                     (3879, 0x2177, 53, 25, 0x0b61, 60)]:
        def half(x):
            return struct.unpack(">e", x.to_bytes(2, "big"))[0]

        # Each exact difference here fits in a binary64 significand.
        exact = half(d) * ds * q - half(m) * ms
        f32 = struct.unpack(">f", struct.pack(">f", exact))[0]
        ref, new = (struct.pack(">e", v).hex() for v in (f32, exact))
        key = f"at={offset} ref={ref} new={new}"
        require(key in log and ref != new, key)
        print("WQ_B", key, "rounded", f32.hex())


def main():
    links = set(re.findall(r"\]\(([^)]+)\)", read("kernels.md")))
    for name in sorted(links):
        require((ROOT / name).is_file(), name)
    profiles = json.loads(read("profiles.json"))
    for tag in ("p17h", "p17i"):
        flags = profiles[tag]["changes_from_perf16e"]
        print(tag, {k: flags.get("DS4_MI50_" + k) for k in
                    ("RT17", "WIN17", "FAT17", "DENSE17", "FUSE_PUBLISH")})
    for gpu in (1, 3):
        data = read(f"p17-router17prod-{gpu}.log")
        for t in (1, 2):
            for mode in ("prod", "early"):
                key = f"T={t} mode={mode} exact=40 median="
                print(gpu, next(line for line in data.splitlines() if line.startswith(key)))
    for gpu in (0, 2):
        data = read(f"p17-win217prod-{gpu}.log")
        require(data.count("full parity maps=42") == 2 and "PASS T2 k5" in data, gpu)
        for ty in ("IQ2_XS", "IQ2_XXS"):
            print(gpu, ty, re.findall(ty + r" ordinary pairs=(\d+) saved_us=([\d.]+)", data))
    for study, mode in (("woastage", "batch521"), ("slabreuse", "tiled663")):
        values = []
        for gpu in range(4):
            data = read(f"p17-fat17{study}-{gpu}.log")
            lines = [line for line in data.splitlines() if f" mode={mode} " in line]
            require(len(lines) == 1 and "exact=2 guards=0" in lines[0], (study, gpu))
            values.append(float(re.search(r"median_pct=([+\d.]+)", lines[0])[1]))
        print(mode, min(values), max(values))
    replay()


if __name__ == "__main__":
    main()
