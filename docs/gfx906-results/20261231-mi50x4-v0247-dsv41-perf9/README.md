# Time to first content for the last long requests on four MI50s

On 2026-12-31 we compared [perf8b](../20261231-mi50x4-v0247-dsv41-perf8/README.md)
with `perf9` (`84b6df63c`), `perf9b` (`a8b5ba7a5`), `perf9c`
(`f960f7ed5`), `perf9d` (`3a1a7d08f`), `perf9e` (`b7c73d15b`)
and `perf9f` (`1168dcc3a`) on the live DeepSeek-V4.1-Flash 1214 IQ2_XS
service. The server has four 32 GB MI50s, an EPYC 7302,
107 GiB of RAM and ROCm 10. The weights, tokenizer, layer split
(10/10/10/10), five routed experts per token per layer, 16 CPU threads, 768-token chunks, eight 262,144-token slots,
vision and 32 GiB of SSD KV storage were unchanged. We initialized
each new build with the same expert placement profile. When we
restarted perf9c for the staggered control, it reused the profile
saved at shutdown (4,719 CPU experts instead of 4,717).

## Why the last requests waited

The previous scheduler could start an answer as soon as the last GPU
finished its prompt. Each independent decode turn stopped all four
prefill workers. In the previous eight-prompt trial, the first seven
32-token responses spent 8.59 s between first content and the end of
the response. Each ran separately before the last prompt finished.

The [pipeline controller](../../../engine/src/dsv41_mi50/ds4_model.cu)
now gives adjacent prompts a chance to share a generation turn. The
first completed prompt still starts immediately. A subsequent ready row
can wait for one more complete row while all four GPUs continue to work
on prefill. The final row stays with the ordinary scheduler. With eight
uniform prompts and no other active answers, the expected groups in
pipeline order are 1, 2–3, 4–5, 6–7 and 8. This can delay the earlier
member of a pair. It reduces how often generation blocks the last GPUs
from completing the rest of the batch.

This policy applies when at least four fresh text prompts start together
without an ongoing answer. Each input must have 768–4,096 tokens, and
the longest can exceed the shortest by at most 25%. A ready prompt
does not wait for a partner if another answer is running, either
request stops, or the next row yields. The controller stops waiting
after 10 s. This bounds the wait it requests, excluding polling,
worker synchronization and time to send content. The existing
four-stage checks still require every stage to save its restore points
and the head to copy logits before publication.

The [answer scheduler](../../../engine/src/dsv41_mi50/ds4_main.cpp)
combines the initial budgets for newly published answers at one pause
up to a maximum of 64 rounds. When a previous answer is still active
the turn stays at four rounds. The server retains the [existing
settings](../../../deploy/mi50/dsv41-perf-env.json) including 32 initial
rounds per new answer. The server already had `DS4_CPIPE_K=auto` in
its environment. It is required for the continuous pipeline. The engine
disables both interleaving and the continuous pipeline by default.

## Why the first build needed another change

The [first](p9new.jsonl) and [second](p9alternate.jsonl) sets on
`perf9` reduced median relative time to last content start by 7.5%
across six trials. Median relative per-stream decode decreased by 4.3%.
During prefill the ordinary continuous generation pipeline was disabled
because its default transfers use the same two slots as prefill. The
first trial therefore ran the two answers together in a single step,
without overlapping steps. In one burst of eight, only six conversations
were running at first content. The last two started as a second group.
The last wait increased from 61.62 to 63.98 s.

On `perf9b` the first turn of a newly formed pair can use two independent
decode cohorts. The controller still parks the prefill workers. The
compute streams keep their FIFO order, and transfer slots 2 and 3 keep
decode separate from prefill slots 0 and 1. Each turn counts the token
already sent on each stream and charges one round for both cohorts
together. The pipeline drains before workers resume. A pending input,
stop, context limit or output limit can end the turn early. Ordinary
generation retains its original slots and policy.

## Keeping a burst together

On `perf9b`, the scheduler could wait up to 100 ms for a burst once
four fresh long prompts arrived within the initial 50 ms. In [set A](p9bnew.jsonl)
the first eight requests started within 2 ms on the client. The
engine reported three running conversations during the first answer.
The first three prompts started together. The other five waited about
22.7 s to enter prompt processing. The last wait was 59.30 s, close to
59.47 s on `perf8b`. In [set B](p9balternate.jsonl) all eight were active
and the last wait fell from 61.62 to 58.89 s. Across all six matched
groups, the median relative changes on `perf9b` were −7.14% for the
last wait and +1.79% for median decode. All output hashes matched.

[HTTP input processing](../../../terminal/serve/server.py) serializes
tokenization. The engine can also be busy saving or restoring slots.
Simultaneous HTTP sends do not guarantee simultaneous engine admission.
The measurements do not separate the time spent in these two operations.

On `perf9c`, two fresh long prompts can start the extended wait when
the engine has at least four slots. Each wait ends as soon as the
next line arrives or after one quiet window. The upper bound for
waiting is four windows from the first prompt, capped at 250 ms.
This gives 50 ms per wait and 200 ms overall on this deployment.
A full group, a short prompt or an active answer prevents further
extension. Already queued lines can still enter without waiting,
and slot setup time can exceed the deadline.

## Experiments with two more requests

With eight fresh reads of about 2,546 tokens each, we sent two
additional short requests after the service reported eight active
requests twice. With simultaneous long inputs, both short requests
on [perf9c](p9cover.jsonl) waited 52.56 s for first content. With one
long request sent 0.7 s in advance, the [short waits](p9cstagger.jsonl)
were both 58.60 s. All answers had 32 generated tokens. These HTTP
counts describe active requests. The server reports them outside the
native slot view, so we could not observe individual GPU stages.

We tested three changes after perf9c and rolled all three back.
The installed scheduler still checks for available slots at the
start of the prompt batch, so late requests can wait for the full
batch after the first slot becomes available.

In `perf9d` the scheduler allowed a short prompt to interrupt a batch
after an early answer released its slot. The controller saved progress,
drained workers and resumed the unfinished prompts after the short turn.
The six regular groups on `perf9d` improved median relative time to
last content by 12.46% ([A](p9dnew.jsonl), [B](p9dalternate.jsonl)).
But both [late short requests](p9dover.jsonl) waited 64.57 s,
up from 52.56 s on `perf9c`. This triggered a rollback. The first
long input reached the engine about seven seconds before the next
seven despite simultaneous HTTP sends. A count of outstanding short
requests did not show how many earlier long requests were still in
the event queue. With seven free slots and seven earlier long inputs,
the scheduler could use up the single interruption before a short
request could enter. A deterministic test reproduced this failure.

On `perf9e` the reader tracked the FIFO positions of pending short
requests. The scheduler used those positions before yielding. This
reduced the [short waits](p9eover.jsonl) to 14.79 and 17.01 s, with
all ten response hashes matching the control. The group took 63.50 s
instead of 55.43 s. On the staggered test the [first response hash
differed](p9e-rejection.log). The reference check aborted before
writing timings. We rolled this build back. These observations do
not isolate the cause of the mismatch.

The last trial, `perf9f`, preserved the first interruption of the leader
and allowed one more handoff for a confirmed short request after a slot
opened. For [simultaneous arrivals](p9fover.jsonl) the short waits fell
to 14.89 and 16.79 s. All ten responses matched. The last long wait
increased from 54.17 to 61.35 s and the whole group took 62.53 s
instead of 55.43 s. For [staggered arrivals](p9fstagger.jsonl) the
short waits were 18.13 and 20.05 s. The ten prompt hashes, lengths
and finish reasons matched, but nine output hashes differed from
[the control](p9cstagger.jsonl). This failed the acceptance check.
The control used the expert profile saved on shutdown. Scheduling
and expert placement both varied. The data cannot attribute the
hash difference to one of them.

The service returned to `perf9c`. Commit `c754e13e8` restores its
scheduler in the source tree. No change to expert count, precision
or decoding options was used to improve these measurements.

## Twelve long prompts on eight slots

The [twelve-client test](p9twelve.py) sent 14,434 fresh input tokens
across twelve prompts of 1,202–1,205 tokens each. All clients sent
their inputs together. Each answer contained 32 generated tokens.
The table reports time to first content by rank and wall time in
seconds, followed by median decode in tokens/s per stream.

| Build | First | Median | Next to last | Last | Wall time | Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [perf9c](p9ctwelve.jsonl) | 6.87 | 25.98 | 44.38 | 47.86 | 49.00 | 21.39 |

This is a single capacity check on the restored build. We did not
run these twelve inputs on perf8b.

## Matched trials

Each set used three separate groups. The first had eight inputs near
2,546 tokens and 32 generated tokens per answer. The others had eight
and four inputs near 3,192 tokens and 128 generated tokens per answer.
The client measured time from sending each request to the first nonempty
content event over loopback HTTP. One event can contain several tokens.
The ranks below use increasing time to first content within each run.
Arrival order can change between runs. Wall time includes all trailers.
Decode is the median per-stream generation rate after first content.

Set A used [these baseline inputs](p9base.jsonl) and the [matching
candidate run](p9cnew.jsonl). Compilation on the host overlapped part
of the second baseline group and the start of the third. Set B used
[different fresh inputs](p9ref.jsonl) and the [same inputs on the
candidate](p9calternate.jsonl). No build ran during set B. Each matched
pair used one run per build. The sample is too small to estimate production percentiles.
We let the SSD cool between sets on the last build. Each group starts
its clock with the HTTP sends. Temperature, slot setup and the order in
which the server handles simultaneous inputs can affect results.

All 40 uncached requests had identical input and response hashes, usage
counts and end reasons. The following tables compare `perf8b` with
`perf9c`. The shape is requests × generated tokens per answer. Times
are in seconds. The last column gives median tokens/s per stream.

| Set | Shape | First | Median | Next to last | Last | Wall time | Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 8 × 32 | 9.79 → 9.63 | 36.49 → 33.54 | 53.02 → 45.58 | 59.47 → 52.12 | 60.69 → 53.32 | 25.45 → 24.32 |
| A | 8 × 128 | 11.24 → 11.10 | 52.42 → 49.34 | 82.25 → 69.54 | 93.91 → 82.29 | 98.93 → 87.25 | 15.46 → 16.07 |
| A | 4 × 128 | 11.44 → 11.50 | 29.78 → 31.21 | 35.87 → 31.21 | 47.96 → 44.11 | 52.98 → 49.04 | 15.33 → 16.04 |
| B | 8 × 32 | 10.28 → 9.82 | 35.66 → 33.70 | 54.34 → 45.61 | 61.62 → 52.15 | 62.79 → 53.36 | 25.52 → 24.65 |
| B | 8 × 128 | 12.32 → 12.07 | 56.21 → 51.09 | 87.55 → 71.93 | 100.04 → 84.98 | 104.96 → 89.93 | 15.00 → 15.77 |
| B | 4 × 128 | 11.87 → 11.66 | 30.65 → 31.60 | 36.95 → 31.60 | 49.40 → 44.74 | 54.37 → 49.72 | 14.96 → 15.77 |

The change at each rank is in seconds. Positive values mean a longer
wait. Changes describe positions in the group. A prompt can occupy a
different position on each run.

| Set | Shape | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 8 × 32 | -0.16 | +1.53 | -5.05 | +0.37 | -6.26 | -0.84 | -7.44 | -7.36 |
| A | 8 × 128 | -0.13 | +6.72 | -5.04 | +2.84 | -8.99 | -0.68 | -12.71 | -11.62 |
| A | 4 × 128 | +0.07 | +7.52 | -4.66 | -3.85 | — | — | — | — |
| B | 8 × 32 | -0.46 | +4.19 | -2.90 | +1.72 | -5.63 | -1.23 | -8.74 | -9.47 |
| B | 8 × 128 | -0.25 | +6.12 | -6.44 | +1.21 | -11.44 | -3.09 | -15.62 | -15.06 |
| B | 4 × 128 | -0.21 | +7.24 | -5.35 | -4.66 | — | — | — | — |

Across all six matched groups, the median relative wait for the last
request fell 12.37%. The wait for the next to last request fell 14.97%,
and total wall time fell 11.97%. The median relative change in the
first wait was -1.71%. The within-group median wait fell 5.68%.

The last request started earlier in all six groups. Of the 40 positions,
29 received content earlier. The largest additional wait at one position
was 7.52 s. Matching by input instead of rank, 21 of 40 requests started
earlier. Within each group, client send times were at most
1.38 ms apart. The server could process the same input at different ranks.

Across all groups, median per-stream generation speed increased 4.27%.
The changes ranged from -4.43% to +5.39%. In the four groups with
128-token answers, the maximum time between nonempty content events
was 239 ms on perf9c and 255 ms on perf8b.

## Regression checks

The [ordinary HTTP tests](p9cdecode.jsonl) used 128 output tokens
per request. The table shows medians of three trials. Total throughput
includes prompt processing. Repeats can use KV. All 45 response hashes
matched the [prior measurements](../20261231-mi50x4-v0247-dsv41-perf8/p8decode.jsonl).

| Concurrent requests | Decode per stream | Total throughput |
| ---: | ---: | ---: |
| 1 | 29.49 tok/s | **29.46 tok/s** |
| 2 | 28.54 tok/s | **56.57 tok/s** |
| 4 | 24.27 tok/s | **94.82 tok/s** |
| 8 | 17.22 tok/s | **133.14 tok/s** |

A [fresh 2,546-token input](p9extra.jsonl) took 9.0757 s in the prompt phase,
or **280.53 new tokens/s real prefill**. A repeat reused 2,545 tokens
and read one new token. Its **effective rate** was **47,588.79 tokens/s**
including reuse. The single response hashes differed. In two repeated groups
of eight, all cached reads reused all but the last input token. The
two cached runs matched each other. In six of eight cases the cached
answer differed from a fresh read.

After [one client disconnected](p9extra.jsonl) at 17 s, the other
three received all 32 tokens. The queue drained without restarting
the engine. The client checked total active requests. It did not
record the GPU stage of the disconnected request.

The [mixed tests](p9mixed.jsonl) measured long answers during prefill.
The largest gap in the 256-token answer that started with a long
prompt was 172 ms. When a new long prompt arrived after the first
12 events on each of seven streams, the largest gap on those streams
was 192 ms. With two late prompts competing with a 512-token answer,
the largest gap in that answer was 175 ms.

All 40 [sampling and decoding checks](p9csmoke.jsonl) passed, including
the repeated sampling and penalty cases. The [tokenizer check](p9tokenizer.log)
used the installed tokenizer and the expected llama.cpp IDs.

## On the restored service

After rollback the same `perf9c` binary read the profile saved by
the earlier run. The [startup records](p9placement.log) show 4,719
experts in host memory,
compared with 4,717 on the initial profile. The profile can accumulate
routing counts while the server is running. The initial digest in the
[runtime record](p9cruntime.json) refers to the starting file used for
the matched comparison. It does not identify the later saved counts.
The seven startup lines in the record correspond to perf9c, perf9d,
restored perf9c, perf9e, restored perf9c, perf9f and restored perf9c.
Each change required reloading the model and temporarily interrupted
service. During load we paused reads to let the NVMe drive cool.

We repeated set B on that process. The prompt hashes and token counts
matched. All 20 prompts were fresh. The table shows seconds to first
content, seconds to completion for the whole group, median decode in
tokens/s per client and the number of responses that differed from
the first `perf9c` run.

| Shape | First | Next to last | Last | Wall time | Decode | Different hashes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [8 × 32](p9creheat.jsonl) | 9.72 | 45.00 | 51.25 | 52.39 | 26.47 | 7/8 |
| [8 × 128](p9csustain.jsonl) | 11.20 | 70.26 | 83.07 | 87.76 | 16.76 | 8/8 |
| [4 × 128](p9csustain.jsonl) | 11.66 | 31.25 | 44.20 | 48.89 | 16.28 | 4/4 |

We also repeated the [short-prompt throughput test](p9csteady.jsonl)
on the restored service. Each client received 128 tokens. The table
gives medians of three trials for each concurrency level. The first
trial at a level includes new inputs and repeats can reuse KV.

| Concurrent requests | Decode per stream | Total throughput |
| ---: | ---: | ---: |
| 1 | 32.14 tok/s | **32.08 tok/s** |
| 2 | 31.42 tok/s | **61.78 tok/s** |
| 4 | 28.67 tok/s | **110.63 tok/s** |
| 8 | 20.66 tok/s | **158.85 tok/s** |

All 45 response hashes in this repeat differed from the first process.
These rates describe the running service. We exclude these repeats
from the paired scheduler speedup. A matching token count does not
establish identical content or quality. The same binary can produce
different output after reloading the saved placement or reusing KV.
The measurements do not separate the effects of placement, numerical
rounding and execution order. No quality score was inferred from the
hashes. In a separate [arithmetic check](p9check.jsonl) each of eight
simultaneous clients received its own expected integer. This only tests
those eight prompts. The server kept all eight slots and ended the run
healthy with zero automatic container restarts.

## Reproduction

Run [verify.py](verify.py) with Python 3 to verify the archived groups,
decode hashes, cache counts and runtime. [The comparison tool](../../../tools/mi50_tail_compare.py)
also works on other cold runs and rejects unpaired or incomplete results.
The [runtime record](p9cruntime.json) identifies the executable and settings.

For an exact replay, build the benchmark commits listed above. The
subsequent v0.2.48 merge changed the HTTP frontend. Use the same
0.2.47 frontend as the benchmark. From the repository root, use an idle
service with the same model and starting placement on each build.
Use separate empty test stores on the two builds or fresh prefixes
absent from both stores. Do not clear live slots. The live comparison
excluded only newly saved benchmark records matching the full token
sequence of a synthetic prompt. The harness reads the service key
from its local configuration. The result files contain timing, usage
and hashes.

```sh
out=docs/gfx906-results/20261231-mi50x4-v0247-dsv41-perf9
export PYTHONPATH=tools
python3 "$out/p9burst.py" >p9base.jsonl
python3 "$out/p9burst.py" --alternate >p9ref.jsonl
# Switch to the candidate with a separate store.
python3 "$out/p9burst.py" >p9cnew.jsonl
python3 "$out/p9burst.py" --alternate >p9calternate.jsonl
python3 tools/mi50_tail_compare.py p9base.jsonl p9cnew.jsonl
python3 tools/mi50_tail_compare.py p9ref.jsonl p9calternate.jsonl
python3 "$out/p9twelve.py" >p9ctwelve.jsonl
python3 "$out/p9check.py" >p9check.jsonl
python3 tools/mi50_overflow.py >p9cover.jsonl
python3 tools/mi50_overflow.py --stagger >p9cstagger.jsonl
# On a fresh store, run the eight prompts from the alternate group
# immediately before p9extra.py to make their cache records available.
PYTHONPATH="$out:tools" python3 - >p9creheat.jsonl <<'PY'
from p9burst import Bench, Namespace, Path, groups
args = Namespace(config=Path.home() / "strata-data/config/dsv41.json",
                 port=8095, mode="parallel", timeout=260, reference=None)
b = Bench(args)
b.run("eight", dict(groups(True))["eight"])
assert not b.errors
PY
python3 "$out/p9extra.py" >p9extra.jsonl
python3 tools/mi50_stream_overlap.py --prefix Tahitian --cases stream256 full two_reads >p9mixed.jsonl
```

[Admission](../../../tools/test_mi50_admission.py), [resume](../../../tools/test_mi50_resume.py)
and [barrier](../../../tools/test_mi50_prompt_gate.py) tests use the
production scheduler with simulated device calls. [The two-cohort test](../../../tools/test_mi50_pair_pipe.py) checks
transfer slots, budgets, cancellation and pending lines. The tests check paired
publication, cancellation, timeout, state restoration and the limit
on the initial turn. The [comparison tests](../../../tools/test_mi50_tail_compare.py)
exercise the archived measurements and invalid pairs. The [overflow tests](../../../tools/test_mi50_overflow.py)
reject missing overlap, incomplete groups, unexpected KV reuse and
incorrect send times.
