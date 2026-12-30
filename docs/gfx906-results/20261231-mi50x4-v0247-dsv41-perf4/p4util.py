"""Sample busy percentages of the four physical GPUs only during the concurrent prompt test."""
from pathlib import Path
import json
import time

cards = sorted(Path('/sys/class/drm').glob('card[0-9]*/device/gpu_busy_percent'))
assert len(cards) == 4
progress = Path('p4parallel.jsonl')
start = time.monotonic()
while not progress.exists() and time.monotonic() - start < 360:
    time.sleep(.2)
assert progress.exists()
start = time.monotonic()
with open('p4util.jsonl','x') as out:
    while time.monotonic() - start < 360:
        done = progress.read_bytes().count(b'\n')
        if done >= 3:
            break
        busy = [int(p.read_text()) for p in cards]
        print(json.dumps(dict(elapsed=round(time.monotonic()-start,3), n=(1,2,8)[done], busy=busy)),file=out,flush=True)
        time.sleep(.25)
