#!/usr/bin/env python3
"""Temporary, per-card MI50 board limits for a supervised long prefill test.

Dry run by default. A parent must keep stdin open for the duration of a
single test. EOF, any input, timeout, errors and ordinary termination
signals end the session. Use an independent thermal guard on the test
process. This helper neither pauses requests nor changes safety limits.
"""
import argparse
from pathlib import Path
import select
import signal
import sys
import time

WATT = 1_000_000
DEFAULT = 225 * WATT


def budget(edge, hotspot, hbm):
    """Integer temperatures in degrees C. A session can only step down."""
    if not all(0 < t <= 125 for t in (edge, hotspot, hbm)):
        raise ValueError("invalid amdgpu telemetry")
    spare = max(0, min(80 - edge, 88 - hotspot, 83 - hbm))
    return min(145, 100 + 5 * (spare // 2)) * WATT


def devices():
    result = []
    for i in range(1, 5):
        d = Path(f"/sys/class/drm/card{i}/device")
        if (d / "vendor").read_text().strip() != "0x1002" or (d / "device").read_text().strip() != "0x66a1":
            raise RuntimeError("expected four MI50s at card1 through card4")
        hw, = (d / "hwmon").glob("hwmon*")
        if (hw / "name").read_text().strip() != "amdgpu":
            raise RuntimeError("unexpected driver")
        if (int((hw / "power1_cap_default").read_text()) != DEFAULT or
                int((hw / "power1_cap_min").read_text()) > 100 * WATT or
                int((hw / "power1_cap_max").read_text()) < DEFAULT):
            raise RuntimeError("unexpected board limits")
        result.append(hw)
    return result


def run(cards, apply, stop, log):
    paths = [hw / "power1_cap" for hw in cards]
    if len(set(paths)) != 4 or any(int(p.read_text()) != DEFAULT for p in paths):
        raise RuntimeError("expected four boards at their default 225 W")
    limits = [DEFAULT] * len(paths)
    try:
        while True:
            readings = [tuple(int((d / f"temp{j}_input").read_text()) // 1000 for j in (1, 2, 3))
                        for d in cards]
            new = [min(old, budget(*temps)) for old, temps in zip(limits, readings)]
            if apply and any(int(p.read_text()) != limit for p, limit in zip(paths, limits)):
                raise RuntimeError("another process adjusted a board")
            if new != limits:
                for i, p in enumerate(paths):
                    if apply and limits[i] != new[i]:
                        if int(p.read_text()) != limits[i]:
                            raise RuntimeError("another process adjusted a board")
                        p.write_text(f"{new[i]}\n")
                        limits[i] = new[i]
                        if int(p.read_text()) != limits[i]:
                            raise RuntimeError("board rejected requested limit")
                limits = new
                log("set" if apply else "dry-run", *[w // WATT for w in limits])
            if stop():
                break
    finally:
        if apply:
            failures = []
            for limit, p in zip(limits, paths):
                try:
                    if limit != DEFAULT and int(p.read_text()) == limit:
                        p.write_text(f"{DEFAULT}\n")
                    if int(p.read_text()) != DEFAULT:
                        failures.append(str(p))
                except (ValueError, OSError):
                    failures.append(str(p))
            if failures:
                raise RuntimeError(f"check board limits {failures}")
            log("restored")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="temporarily reduce board limits")
    args = parser.parse_args()
    end = time.monotonic() + 3900
    done = False

    def terminate(*_):
        nonlocal done
        done = True

    def stop():
        return not args.apply or done or time.monotonic() >= end or bool(select.select([sys.stdin], [], [], .5)[0])

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, terminate)
    run(devices(), args.apply, stop, lambda *a: print(*a, flush=True))


if __name__ == "__main__":
    main()
