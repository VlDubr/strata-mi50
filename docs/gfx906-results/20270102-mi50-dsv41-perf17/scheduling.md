# Scheduling and late arrivals, perf17 A–I

With eight streams busy, the maximum time to first content for six
short arrivals fell from **19.77 s** in [E](p17e-sat.jsonl) to **1.64 s**
in [H](p17h-sat.jsonl) and **1.41 s** in [I](p17i-sat.jsonl). Initial
prompt cache hits also increased.
In a separate test with longer prompts and an early slot release,
the second arrival waited **3.21 s** in H, up from **2.26 s** in G. In I the first
arrival had already finished when the second started, so the release test
has a separate result.

The configured per-card power cap was 105 W for mix, stress and the
completed H concurrent prompt and prefix boundary tests. Saturation,
series, delay and release used 225 W per card. The thermal summaries
omit power samples.

## Cold retrieval with side traffic

Times are seconds to first token (TTFT) from one run per build and suite. The
131,072-token mix adds one request at each of two read targets. The
65,536-token stress run sends bursts of 2, 4 and 8. The last column gives
the median within the eight-request burst. Each suite has
its own reference.

| Build | Mix long | Mix sides in order | Stress long | Stress max by burst | Last burst median |
|---|---:|---:|---:|---:|---:|
| [16e](../20270101-mi50-dsv41-cold16/p16emix-131072.jsonl) | 328.01 | 25.25 / 26.10 | — | — | — |
| [A](p17amix-131072.jsonl) | 292.12 | 1.55 / 1.40 | 176.80 | 1.81 / 2.53 / 28.13 | 15.41 |
| [B](p17bstress-65536.jsonl) | 288.43 | 1.40 / 1.04 | 156.98 | 1.57 / 2.24 / 4.07 | 2.63 |
| [C](p17cmix-131072.jsonl) | 286.73 | 1.56 / 1.32 | 158.80 | 1.97 / 2.67 / 4.47 | 3.03 |
| D | 287.98 | 1.40 / 1.12 | 156.93 | 1.60 / 2.23 / 4.07 | 2.64 |
| E | 279.79 | 1.42 / 1.34 | 152.47 | 1.70 / 2.47 / 4.16 | 2.71 |
| F | 277.92 | 1.37 / 1.34 | 151.45 | 1.82 / 2.36 / 4.00 | 2.56 |
| G | 273.69 | 1.17 / 1.02 | 150.31 | 1.58 / 2.19 / 4.19 | 2.74 |
| [H](p17hmix-131072.jsonl) | 271.75 | 1.13 / 1.17 | 149.10 | 1.61 / 2.41 / 4.20 | 2.77 |
| [I](p17imix-131072.jsonl) | 267.46 | 1.13 / 1.44 | 147.09 | 1.60 / 2.55 / 4.07 | 2.63 |

[Mixed replay](mixed.py) checks model, input and output hashes, usage,
finish and correctness. Every build matched all three mix answers against
16e and all 15 stress answers against [A](p17astress-65536.jsonl), with
zero cached tokens and three correct retrieval positions. All stress
bursts finished before the long request. The largest change in stress
came between A and B. [H](p17hstress-65536.jsonl) returned the first token of the long
request sooner than B with a slightly higher last-burst maximum.
[I](p17istress-65536.jsonl) cut the last-burst maximum by 0.13 s from H.
Its second mix arrival waited 0.28 s longer.

Observed read positions were 33,539 and 100,617 for mix and 14,895,
26,811 and 41,706 for stress. C reached the triggers at 32,768 and
98,304 for mix and 16,384, 28,672 and 40,960 for stress. Its side
latencies therefore include different chunk boundaries. Across A–I the
[mix](p17imix-131072-thermal.json) and
[stress](p17istress-65536-thermal.json) thermal summaries recorded no
cooling pauses. Peak junction readings ranged from 84 to 88 °C for mix
and 77 to 81 °C for stress.

## Eight initial streams and two cold arrivals

The [client](../../../tools/mi50_saturated17.py) requests 512 completion
tokens from each initial stream. Once all eight have sent 12 nonempty
SSE fragments, it submits two more requests with 38 and 37 prompt
tokens and 32 completion tokens each. All six tail prompts per build were
uncached. [Replay](saturation.py) reconstructs input digests and checks
output hashes, token counts, finishes and overlap across three waves.
D, E, G, H and I match on all 30 responses per build.

Aggregate rates are medians of wave completion tokens divided by wall
seconds from the first send through the last response in the group.
Decode is the median of per-wave median initial rates between first and
last content. Gap p95 is the median of the initial streams' p95s. Max
is the largest observed initial gap. Cache counts show how many initial
prompts had a hit in each wave.

| Build | Cached / 8 | Initial tok/s | Decode tok/s | All 10 tok/s | Tail TTFT median / max s | Gap p95 / max ms |
|---|---|---:|---:|---:|---:|---:|
| [D](p17d-sat.jsonl) | 8, 4, 3 | 194.26 | 26.61 | 182.67 | 19.70 / 19.98 | 43.1 / 975.9 |
| [E](p17e-sat.jsonl) | 8, 3, 3 | 189.78 | 26.52 | 178.83 | 19.77 / 19.77 | 42.5 / 89.3 |
| [G](p17g-sat.jsonl) | 8, 8, 8 | 207.91 | 26.29 | 211.16 | 1.68 / 1.93 | 44.9 / 133.2 |
| [H](p17h-sat.jsonl) | 8, 8, 8 | 217.08 | 27.46 | 220.47 | 1.59 / 1.64 | 42.7 / 196.0 |
| [I](p17i-sat.jsonl) | 8, 8, 8 | 217.82 | 27.56 | 221.23 | 1.38 / 1.41 | 43.7 / 155.4 |

Both arrivals in G, H and I produced content while all eight initial
streams were still generating. In D and E even the earlier of the two
first fragments arrived after at least one initial stream had finished
generating. For each 512-token stream the last content time is
`start + ttft + 511 / decode`. Client overlap alone cannot identify
the engine path. G and H have identical initial cache counts and
token usage. H gained 4.4% in initial aggregate rate and had a larger
worst gap. In I both arrivals sent content at least 16.65 s before
the earliest initial stream's last fragment. Relative to H the initial
aggregate changed by +0.3% and the median tail TTFT fell by 0.21 s.
Each maximum comes from only three waves.

## 512-token series without arrivals

Three waves per level, all initial prompts cached. G, H and I match
on all 27 input and output hashes and token counts. Eight-client aggregate
throughput rose 3.6% from G to H and 2.1% from H to I.

| Build | One aggregate / decode tok/s | Eight aggregate / decode tok/s | Eight max gap ms |
|---|---:|---:|---:|
| [F](p17f-series.jsonl), separate replay | 40.78 / 40.80 | 218.06 / 27.56 | 78.8 |
| [G](p17g-series.jsonl) | 41.47 / 41.49 | 218.11 / 27.55 | 81.1 |
| [H](p17h-series.jsonl) | 42.91 / 42.94 | 225.90 / 28.54 | 90.0 |
| [I](p17i-series.jsonl) | 43.45 / 43.47 | 230.74 / 29.16 | 76.8 |

F and G produced different output hashes from identical inputs in every
wave for client 0 in the single-stream test and clients 0 and 5 in
the eight-stream test (zero-based).
F's [single SAT wave](p17f-sat.jsonl) has the same two mismatches
against G. The matched SAT and series speed comparisons exclude F.
SSE hashes check repeatability. The cold retrieval suites separately
check answer correctness.

## Longer late prompts and a released slot

Here the two requests have a system message, 84 and 83 prompt tokens
and 32 completion tokens apiece. Both prompts were cold in every wave.
[Delay replay](tail.py) compares inputs, usage and response hashes
across three delays and both builds. All 60 paired responses matched. Each delay has two waves of eight
512-token streams, all initially cached. TTFT is measured from each
request's own send. The skew is the median observed interval between sends.

| Build and delay ms | Skew ms | First / second median TTFT s | Initial tok/s | Initial max gap ms |
|---|---:|---:|---:|---:|
| [G, 0](p17g-delay0.jsonl) | 0.36 | 3.65 / 3.61 | 205.01 | 111.5 |
| [G, 50](p17g-delay50.jsonl) | 50.11 | 3.67 / 3.62 | 205.33 | 146.6 |
| [G, 200](p17g-delay200.jsonl) | 200.15 | 3.68 / 3.61 | 203.91 | 129.7 |
| [H, 0](p17h-delay0.jsonl) | 0.20 | 3.49 / 3.45 | 213.60 | 95.9 |
| [H, 50](p17h-delay50.jsonl) | 50.17 | 3.50 / 3.45 | 213.41 | 187.8 |
| [H, 200](p17h-delay200.jsonl) | 200.19 | 3.53 / 3.45 | 213.30 | 143.8 |

The separate release test starts seven 384-token streams and one
96-token stream. The first arrival follows the 12-fragment trigger.
The second follows completion of the 96-token client within 0.23 ms.
In all six waves the first arrival had received zero content fragments
when the second was sent. The two requests overlapped for at least
1.18 s. All 30 response hashes matched between [G](p17g-tail.jsonl)
and [H](p17h-tail.jsonl).

| Build | Median send skew s | First / second median TTFT s | Seven long tok/s | Initial eight max gap ms |
|---|---:|---:|---:|---:|
| G | 3.53 | 3.60 / 2.26 | 169.66 | 1,048.5 |
| H | 3.37 | 3.45 / 3.21 | 190.03 | 103.5 |

The release client had a cache miss in waves two and three of G.
All seven long prompts hit in every wave and H also cached the release
prompt throughout. The different release timing and gap extremes limit
attribution of the second arrival's extra 0.96 s to a scheduling change.

### I completed the first arrival before the second send

In [I](p17i-tail.jsonl) the release client still completed 96 tokens.
Client 9 started 0.11–0.16 ms after that completion. All 32 content
fragments from client 8 had arrived in every wave. Its final SSE marker
preceded the second send by 307, 309 and 355 ms. The strict overlap
check rejects all three waves with `first_tail_already_finished`.
The separate `--finished` check requires that single reason in every wave,
completion of client 8 and continued generation on all seven long streams.
All 30 input and output hashes, usage totals and cached token counts
matched G. This comparison checks content across different arrival windows.

Median TTFT was 1.755 s for client 8 and 1.015 s for client 9. The seven
long streams delivered 180.98 tok/s in aggregate. Their maximum gaps by
wave were 1,017.6, 1,016.2 and 1,017.7 ms. The records contain gap
summaries without individual gap timestamps. They cannot place a gap
at a specific admission or establish the cause of the stall.

## Concurrent cold prompts on H at 105 W

[Many replay](many.py) checks [one wave per shape](p17h-many105.jsonl).
Each wave contains 32,768 cold input tokens and 64 output tokens per
client. Times start at the earliest send. First and last mark the
earliest and latest first content across clients. Input rate divides
32,768 by the latter. Wall includes all response trailers.

| Clients × input tokens | First ready s | Last ready s | Wall s | Input tok/s | Max gap ms |
|---|---:|---:|---:|---:|---:|
| 2 × 16,384 | 41.990 | 84.943 | 86.623 | 385.76 | 188.8 |
| 4 × 8,192 | 23.601 | 84.309 | 85.989 | 388.66 | 174.0 |
| 8 × 4,096 | 14.264 | 86.606 | 88.263 | 378.36 | 166.6 |

The [transfer counters](p17h-many105-counters.log) show two single-request
batches for the first wave and batches of four and eight for the next two.
The corresponding chunk counts per prompt were 22, 11 and 6. The earliest
content arrived much sooner with eight clients, while the last client
still waited over 86 s. The prompts and total output counts vary by shape.
The [thermal record](p17h-many105-thermal.json) shows an 83 °C peak
junction temperature and no cooling pauses.

## Prefix boundaries on H at 105 W

The first H attempt at 225 W reached the [100 °C junction guard](README.md)
after seven waves. Those waves are excluded. The [complete run](p17h-edge105.jsonl)
at 105 W repeated each of 19 cases twice. Its [thermal record](p17h-edge105-thermal.json)
shows a peak junction temperature of 86 °C and no pauses.

Eight cached streams each generated 256 tokens. After all eight sent
12 fragments, one or two cold requests joined for 32 tokens apiece.
[Edge replay](edges.py) checks 37 distinct inputs and 29 sets of byte
boundaries from separate one-token and 31-token requests. These cuts
check response bytes independently of SSE grouping. The later first
content from the arrivals preceded the earliest initial stream's last
content by at least 6.418 s. Median initial aggregate was 176.10 tok/s.
The median initial stream p95 gap was 51.2 ms and the maximum was 166.0 ms.

| Late prompt tokens in client order | Median TTFT s in client order |
|---|---:|
| 15 / 16 | 0.79 / 0.84 |
| 31 / 32 | 1.57 / 1.62 |
| 63 alone | 3.05 |
| 64 alone | 3.12 |
| 63 / 64 | 3.18 / 3.23 |
| 79 / 80 | 4.00 / 4.05 |
| 92 alone | 4.43 |
| 93 alone | 4.49 |
| 94 / 94 | 4.74 / 4.74 |
| 95 / 95 | 4.79 / 4.79 |
| 95 / 92 | 4.81 / 4.65 |

The table shows selected case medians. Most unequal pairs put the odd
length first. Pooling odd and even lengths would mix position, prompt
length and concurrency. The largest individual late TTFT was 4.835 s.

## Replay

Run from this directory in the checkout. The two series commands
keep F separate from the matched G/H/I series.

```sh
python3 -B mixed.py --suite mix p17a p17b p17c p17d p17e p17f p17g p17h p17i
python3 -B mixed.py --suite stress p17a p17b p17c p17d p17e p17f p17g p17h p17i
python3 -B saturation.py p17d p17e p17g p17h p17i
python3 -B saturation.py --series p17f
python3 -B saturation.py --series p17g p17h p17i
python3 -B tail.py p17g p17h --delay 0 50 200 --waves 2
python3 -B tail.py p17g p17h
python3 -B tail.py --finished --overlap-reference p17g p17i
python3 -B many.py p17h
python3 -B edges.py p17h
```

To list the F/G mismatches, including the single F SAT wave, compare
corresponding rows directly.

```sh
python3 -B - <<'PY'
import json
from pathlib import Path
for suite in ("series", "sat"):
    def read(tag):
        return [json.loads(x) for x in Path(f"p17{tag}-{suite}.jsonl").read_text().splitlines()]
    f, g = read("f"), read("g")
    assert (len(f), len(g)) == ((6, 6) if suite == "series" else (1, 3))
    for a, b in zip(f, g):
        assert (a["repeat"], a["n"]) == (b["repeat"], b["n"])
        diff = []
        for x, y in zip(a["rows"], b["rows"], strict=True):
            assert (x["i"], x["input_hash"], x["usage"]) == (y["i"], y["input_hash"], y["usage"])
            if x["sha256"] != y["sha256"]:
                diff.append(x["i"])
        print(suite, a["n"], a["repeat"], diff)
PY
```
