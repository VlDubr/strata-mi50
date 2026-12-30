"""Sample the spread of HTTP admissions during the three fresh N=8 live trials.

Start before p5live.py in the same directory. Keep only the time offsets
of the admission events. No request IDs or content are retained.
"""
from argparse import Namespace
import json
from pathlib import Path
import time
from mi50_prompt_batch import Bench


def main():
    b = Bench(Namespace(config=Path.home() / "strata-data/config/dsv41.json", port=8095,
                        reference=None))
    target = Path("p5live.jsonl")
    limit = time.monotonic() + 1500
    with open("p5arrival.jsonl", "x") as out:
        for index in range(1, 4):
            while not target.exists() or target.read_bytes().count(b"\n") < index + 1:
                if time.monotonic() > limit:
                    raise RuntimeError("No matching live run")
                time.sleep(.25)
            time.sleep(1)
            events = b.get("telemetry")["activity"]["events"]
            times = [r["at"] for r in events if r["event"] == "admitted"][-8:]
            assert len(times) == 8 and times[0] >= time.time() - 5
            assert target.read_bytes().count(b"\n") == index + 1
            row = dict(case="fresh" + str(index), admitted_ms=[round((t-times[0])*1000, 3) for t in times])
            print(json.dumps(row), file=out, flush=True)


if __name__ == "__main__":
    main()
