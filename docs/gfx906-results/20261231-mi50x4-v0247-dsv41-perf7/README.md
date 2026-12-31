# Active answer streams during prompt processing on four MI50s

On 2026-12-31, the live DeepSeek-V4.1-Flash 1214 IQ2_XS service moved
from `perf6b` to `perf7` (engine commit `a0fa449cb`). The host has four
32 GB MI50s, an EPYC 7302, 107 GiB of RAM and ROCm 10. The server kept
eight 262,144-token slots, the same balanced initial placement profile,
five routed experts per token per layer, vision, 16 CPU threads and a
32 GiB file-backed SSD KV store. The full six-expert configuration was
outside this comparison.

## What changed

Previously an answer could receive 32 early steps and then wait for the
entire competing prompt. `STRATA_DS4_STREAM_ROUNDS=4` allows four more
decode rounds at a time during eligible text reads. The controller gives
prefill at least 30 ms of work between pause requests. Workers cooperate
at layer boundaries and while waiting for other stages. This is a target
for scheduling, with no fixed upper bound on the time to drain a layer.

The controller drains each compute stream before handing it to the
ordinary decode pool. Prompt transfers keep slots 0 and 1 while decode
uses slots 2 and 3. Interleaved prefill leaves resident expert weights
intact. It retains the original chunk sizes, token histories and restore
points. Finished streams release their slots immediately. New admissions
wait for control to return to the outer scheduler. The server sends
generated tokens directly throughout the turn.

This path requires the four-stage gfx906 prompt pipeline and an active
answer. A solo read still uses the normal prompt optimizations. Image
inputs, a partially reused conversation prefix and unsupported checkpoint
layouts may take a serial path. Disabling `STRATA_DS4_STREAM_ROUNDS`
or setting it to zero restores the previous scheduling policy on restart.
The deployment keeps `STRATA_DS4_SHORT_ROUNDS=32` and the 50 ms prompt
collection window.

## Identical input pairs

Each case ran once per build. All 13 input and output hashes, usage
counts and end reasons matched. Every request reported zero cached
tokens. For the repeat on the new build only newly persisted synthetic
records matching the complete tokenized benchmark prompt were excluded.
No user records were cleared. The client measured time between consecutive
nonempty content events from the local HTTP stream. Empty events, the
wait for the first fragment and the trailing usage event are excluded.
The worst interval among ongoing answers is shown in seconds.

| Case | Gap before | Gap after | New prompt first fragment before → after | Group wall time before → after |
| --- | ---: | ---: | ---: | ---: |
| 64 tokens | 10.556 | 0.182 | 11.95 → 12.84 | 13.21 → 14.06 |
| 128 tokens | 10.585 | 0.399 | 12.09 → 15.95 | 15.77 → 17.15 |
| 256 tokens | 10.567 | 0.220 | 12.01 → 20.40 | 20.40 → 21.61 |
| Late prompt | 10.648 | 0.197 | 11.87 → 15.08 | 16.10 → 17.16 |
| Two streaming replies | 10.634 | 0.213 | 12.06 → 16.00 | 16.61 → 18.29 |
| Both prompts long | 10.730 | 0.218 | 10.73 → 15.07 | 26.27 → 27.32 |

The first three pairs started together. In the last three, the new
3,191–3,193-token prompt started after 12 content events on each active
stream. Each time to first fragment starts at that request's submission.
For the 256-token answer the first client finished in 17.25 s instead
of 20.40 s. The second client's time to first content increased by
8.39 s. Across all six cases the full group took 0.85–1.68 s longer.

## Additional live checks

- A 768-token answer ran for 41.46 s and had a maximum gap of 221 ms.
  It delivered 348 fragments between the second prompt's submission and
  its first content. That prompt finished at 26.19 s, before the answer
  ended. Both requests made progress.
- With all slots occupied, seven answers of 64–160 tokens shared the
  GPUs with a 3,192-token prompt. The largest of their gaps was 245 ms.
  A 512-token answer alongside two long prompts had a 226 ms maximum.
  Those prompts both reached first content after 37.03 s.
- In separate runs the client disconnected the prompt or the active
  answer after 60 answer events. The other stream completed its 160 or
  32 tokens, no requests remained active and the engine generation was
  unchanged.
- With a 3,193-token prompt already in the group, the 25- and 160-token
  requests returned the right five digits in 0.43 s and 1.95 s. A
  160-token request submitted 450 ms after a 3,194-token prompt finished
  in 6.45 s. New arrivals can still wait for a safe admission boundary.

The separate HTTP decode check used 128 generated tokens for each request.
Medians of three runs for one, two, four and eight clients were 29.60,
57.10, 95.44 and 133.78 total tokens/s including prompt time. Decode
per stream was 29.63, 28.81, 24.54 and 17.30 tokens/s respectively.
The first eight-client run measured 109.99 total tokens/s. The next two
measured 133.78 and 133.99 with KV reuse. All 45 output hashes matched
the previous build. The 40 arithmetic, sampling and penalty checks passed
along with the deployed tokenizer test.

A fresh 2,546-token prompt took 9.3172 s with no cached tokens, or
**273.26 new tokens/s real prefill**. A repeat with 2,545 tokens cached
took 82.5 ms, or **30,861 tokens/s effective** including reuse. Only one
token required computation on replay. Eight concurrent fresh
prompts contained 20,363 input tokens in total. The group took 54.22 s
including 32 generated tokens per client. The last first fragment arrived
at 52.35 s.

## Replay consistency

The solo input in [p7extra.jsonl](p7extra.jsonl) produced different
32-token text after reusing 2,545 tokens. The extra [replay checks](p7replay.jsonl)
found the same behavior on two of four inputs in total, Talcum and
Aragonite. All repeated warm runs for each input matched. The one-token
window on replay uses a different arithmetic path from the last chunk
of a full read. These checks do not isolate the first numerical difference.

The [cross-version checks](p7cross.jsonl) also repeated Calcite from
[perf6b](../20261231-mi50x4-v0247-dsv41-perf6/p6extra.jsonl) and Raven from
[perf5c](../20261231-mi50x4-v0247-dsv41-perf5/p5live.jsonl) twice each.
Both reused 2,544 tokens and matched the archived warm output each time.
The earlier Raven cold and warm outputs also differed. These solo checks
have no competing answer and do not enter the interleaving callback.

## Reproduction

Run [verify.py](verify.py) with Python 3 to recalculate gaps from the
saved event timestamps, compare both versions and check the regression
runs. It uses the [previous decode results](../20261231-mi50x4-v0247-dsv41-perf6/p6decode.jsonl).
The [runtime record](p7runtime.json) contains the deployed engine digest,
selected overrides and health status.

Use the repository's [stream benchmark](../../../tools/mi50_stream_overlap.py)
on the service host. Use a fresh prefix with independent KV stores or
separate test instances for matched comparisons. Keep existing user slots.
The client reads credentials from the server configuration and sends
requests over loopback. Keep the same tokenizer and model on both builds.

```sh
python3 tools/mi50_stream_overlap.py --prefix Orbit >p7base.jsonl
# Switch to the candidate with the same initial expert profile.
python3 tools/mi50_stream_overlap.py --prefix Orbit --reference p7base.jsonl >p7exact.jsonl
python3 tools/mi50_stream_overlap.py --prefix North --cases sustain full two_reads >p7stress.jsonl
python3 tools/mi50_prompt_latency.py --prefix Lantern --cases tiny short late_short >p7latency.jsonl
PYTHONPATH=tools python3 docs/gfx906-results/20261231-mi50x4-v0247-dsv41-perf7/p7drop.py >p7drop.jsonl
PYTHONPATH=tools python3 docs/gfx906-results/20261231-mi50x4-v0247-dsv41-perf7/p7extra.py >p7extra.jsonl
PYTHONPATH=tools python3 docs/gfx906-results/20261231-mi50x4-v0247-dsv41-perf7/p7replay.py >p7replay.jsonl
PYTHONPATH=tools python3 docs/gfx906-results/20261231-mi50x4-v0247-dsv41-perf7/p7cross.py >p7cross.jsonl
python3 docs/gfx906-results/20261231-mi50x4-v0247-dsv41-perf7/verify.py
```

The [worker gate stress test](../../../tools/test_mi50_prompt_gate.py),
[admission tests](../../../tools/test_mi50_admission.py) and
[resume test](../../../tools/test_mi50_resume.py) exercise the production
scheduling code with simulated device operations. The live results above
are separate from those tests.
