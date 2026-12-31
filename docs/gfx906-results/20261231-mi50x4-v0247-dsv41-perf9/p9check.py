"""Run eight independent short checks on the restored DeepSeek service."""
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import threading
from mi50_prompt_batch import Bench, digest, require


def question(i):
    return f"Сколько будет {11+i} + {50-2*i}? В ответе напиши только число."


if __name__ == "__main__":
    args = Namespace(config=Path.home() / "strata-data/config/dsv41.json", port=8095,
                     mode="parallel", timeout=60, reference=None)
    b = Bench(args)
    require(b.model == "deepseek-v4.1-flash-1214-uncensored-iq2_xs", "Wrong service")
    require(b.get("status")["concurrency"]["serving"] == 8 and not b.active(), "Service busy")
    gate = threading.Barrier(8)

    def send(i):
        messages = [dict(role="user", content=question(i))]
        row, answer = b.ask(i, messages, gate, False)
        text = answer.strip().rstrip(".")
        return dict(i=i, input_hash=row["input_hash"], sha256=digest(text),
                    ok=text == str(61 - i), finish=row["finish"], usage=row["usage"])

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(send, range(8)))
    print(json.dumps(dict(model=b.model, n=8, rows=rows)))
    require(all(r["ok"] for r in rows), "Incorrect arithmetic response")
