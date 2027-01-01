#!/usr/bin/env python3
"""Score 15 short answers or one three-code retrieval on a local Strata server.

    python3 tools/mi50_quality16.py
    python3 tools/mi50_quality16.py --size 131072 --word Seabird --interleave
    python3 tools/mi50_quality16.py --size 262040 --word Lighthouse

Use the same inputs and separate empty slot stores for each profile. The long
test rejects cached tokens. A wrong answer lowers the score, while an invalid
measurement exits with an error. Stdout contains one JSON report, no free text.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import time

if __package__:
    from .mi50_prompt_batch import Bench, digest, require
    from .mi50_prompt_sizes import SizeBench
else:
    from mi50_prompt_batch import Bench, digest, require
    from mi50_prompt_sizes import SizeBench


SHORT = (
    ("math1", "Calculate 27 * 14 - 38. Reply with the integer only.", "340"),
    ("math2", "What is 15 percent of 260? Reply with the integer only.", "39"),
    ("math3", "Solve 7*x + 5 = 89 for x. Reply with the integer only.", "12"),
    ("en1", "Give the simple past tense of 'bring'. Reply with one word.", "brought"),
    ("en2", "Fill the gap with is or are. 'Each of the boxes ___ empty.' Reply with one word.", "is"),
    ("en3", "Which word means the opposite of shallow: narrow, deep, wide? Reply with one word.", "deep"),
    ("ru1", "Напиши слово «окно» во множественном числе в именительном падеже. Ответь одним словом.", "окна"),
    ("ru2", "Выбери правильное написание из двух вариантов «адрес» и «адресс». Ответь одним словом.", "адрес"),
    ("ru3", "Укажи антоним слова «тихий» из списка «мягкий, громкий, редкий». Ответь одним словом.", "громкий"),
    ("logic1", "Nia arrived before Max. Leo arrived after Max. Who arrived second? Reply with the name only.", "Max"),
    ("logic2", "Every dax is blue. No blue object is square. Can a dax be square? Reply only yes or no.", "no"),
    ("logic3", "Today is Friday. What day is it ten days from today? Reply with the weekday only.", "Monday"),
    ("text1", "Extract the value of beta from 'alpha=17 beta=62 gamma=93'. Reply with digits only.", "62"),
    ("text2", "Сколько раз слово «лес» встречается в строке «лес лиса лес лесник лес»? Ответь цифрой.", "3"),
    ("text3", "Reverse the letters in 'planet'. Reply only with the resulting string.", "tenalp"),
)
SIZES = (65536, 131072, 262040)
LOG = ("The crew inspected the north gate and recorded the temperature.\n"
       "At noon the ferry carried mail and supplies to the island.\n"
       "The evening shift checked the lamps and closed the warehouse.\n")


class QualityBench(Bench):
    # Reuse the deployed tokenizer, without SizeBench's fixed 32-token decode.
    count = SizeBench.count


def long_case(count, size, word):
    require(size in SIZES and re.fullmatch("[a-zA-Z]{1,32}", word), "Invalid size or first word")
    # Three disjoint ranges guarantee distinct synthetic codes.
    a, b, c = (f"K{100000 + i * 300000 + int(digest(f'{word}/{size}/{i}')[:8], 16) % 300000}"
               for i in range(3))

    def render(lines, pad):
        section = LOG * lines
        return (f"{word} shipping log. Remember the three checkpoint codes.\n"
                f"Checkpoint ALPHA has code {a}.\n" + section
                + f"Checkpoint BRAVO has code {b}.\n" + section
                + "End of log." + " x" * pad + "\n"
                + f"Checkpoint CHARLIE has code {c}.\n"
                + "Return the checkpoint codes in this order: BRAVO, CHARLIE, ALPHA. "
                  "Output only the three codes separated by spaces. Do not include labels.")

    base = count(render(0, 0))
    stride = count(render(1, 0)) - base
    require(0 < stride < 512 and base < size, "Unexpected tokenizer stride")
    lines, pad = divmod(size - base, stride)
    for _ in range(4):
        prompt = render(lines, pad)
        delta = size - count(prompt)
        if not delta:
            return prompt, [b, c, a]
        lines, pad = divmod(lines * stride + pad + delta, stride)
        require(lines > 0, "Invalid repeat count")
    raise RuntimeError("Could not reach exact prompt size")


def measure(bench, name, prompt, expected, size=None):
    row, text = bench.ask(0, [dict(role="user", content=prompt)], None, False, max_tokens=48 if size else 16)
    usage, timing = row["usage"], row["timings"]
    result = dict(case=name, input_hash=row["input_hash"], sha256=row["sha256"],
                  prompt_tokens=int(usage["prompt_tokens"]), cache_n=int(timing["cache_n"]),
                  completion_tokens=int(usage["completion_tokens"]), finish=row["finish"],
                  ttft=round(row["ttft"], 4), seconds=round(row["seconds"], 4))
    if size:
        require(usage["prompt_tokens"] == timing["prompt_n"] == size and timing["cache_n"] == 0,
                "Invalid long context or cache hit")
        parts = text.split()
        received = parts if len(parts) == 3 and all(re.fullmatch("K[0-9]{6}", s) for s in parts) else []
        result.update(expected_codes=expected, received_codes=received,
                      correct_positions=sum(a == b for a, b in zip(expected, received)))
        matched = received == expected
    else:
        matched = text.strip().casefold() == expected.casefold()
    result["correct"] = row["finish"] == "stop" and matched
    return result


SIDE_CASES = (
    ("side1", "Apricot warehouse. What is 125 minus 36? Reply with the integer only.", "89"),
    ("side2", "Marble station. What is 105 plus 29? Reply with the integer only.", "134"),
)


def inject(bench, future, size):
    """Send each small request only while the matching long input is being read."""
    rows = []
    deadline = time.monotonic() + bench.args.timeout
    for target, case in zip((size // 4, size * 3 // 4), SIDE_CASES):
        while True:
            if future.done():
                future.result()
                raise RuntimeError("Missed the requested prefill interval")
            require(time.monotonic() < deadline, "No prefill progress before timeout")
            live = bench.get("metrics").get("live") or {}
            done = live.get("prompt_read") or 0
            if (live.get("prompt_total") == size and live.get("reused") == 0 and
                    target <= done < target + size // 8 and not future.done()):
                break
            time.sleep(.5)
        row = measure(bench, *case)
        require(row["cache_n"] == 0, "Invalid side prompt cache hit")
        row.update(target=target, at_read=done, finished_before_long=not future.done())
        rows.append(row)
    return rows


def run(bench, size=None, word=None, *, interleave=False):
    require(bench.model in [m["id"] for m in bench.get("models")["data"]], "Model mismatch")
    require(not bench.active(), "Server busy")
    extra = {}
    require(not interleave or size, "Interleaving needs a long input")
    if size:
        prompt, expected = long_case(bench.count, size, word)
        if interleave:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(measure, bench, "retrieval", prompt, expected, size)
                extra["side_requests"] = inject(bench, future, size)
                rows = [future.result()]
        else:
            rows = [measure(bench, "retrieval", prompt, expected, size)]
    else:
        rows = [measure(bench, *case) for case in SHORT]
    return dict(suite="quality16", model_sha256=digest(bench.model),
                correct=sum(row["correct"] for row in rows), total=len(rows), rows=rows, **extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path.home() / "strata-data/config/dsv41.json")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--size", type=int, choices=SIZES, help="run only the specified long test")
    parser.add_argument("--word", help="distinct first word for each fresh long input")
    parser.add_argument("--interleave", action="store_true",
                        help="also time two short questions at 25 and 75 percent of a fresh long prompt")
    parser.set_defaults(reference=None)
    args = parser.parse_args()
    if args.interleave and not args.size:
        parser.error("--interleave requires --size and --word")
    if args.timeout <= 0 or bool(args.size) != bool(args.word):
        parser.error("Use a positive timeout and provide --size and --word together")
    try:
        report = run(QualityBench(args), args.size, args.word, interleave=args.interleave)
    except RuntimeError as error:
        # Only fixed validation messages and HTTP status codes from the bench.
        raise SystemExit(str(error)) from None
    except Exception as error:
        raise SystemExit(f"Quality measurement failed ({type(error).__name__})") from None
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
