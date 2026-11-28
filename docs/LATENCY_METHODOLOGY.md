# Causal streaming latency methodology

Phase 2 retains the original signal processing delay. It does not turn aligned file output into a latency claim. `evaluation/latency.py`, `tests/test_latency.py` and `scripts/phase2_benchmark.py` implement the measurement and independent known-delay checks. Original reports remain unchanged; Phase 2 evidence is under `reports/phase2/`.

## Definitions and clocks

* **Source capture completion:** sample i is captured at `(i+1)/8000` seconds. This explicit convention includes acquisition of the first sample.
* **Source chunk readiness:** a complete chunk becomes available at capture of its last sample. The harness records both capture-to-output and source-chunk-ready-to-output distributions, so caller batching is not hidden.
* **Signal alignment delay:** native waveform lag plus FIR group delay. The session removes this fixed leading delay and drains it at EOS to preserve sample alignment/count. That removal does not change when bytes become available.
* **Model delay/lookahead:** the current RNNoise binary has 960 samples / 20 ms native waveform lag at 48 kHz, independently checked by native correlation in Phase 1. Source analysis identifies one overlap hop and a separate `delayed_X` hop. Do not add the whole 20-ms analysis window or a second lookahead term on top of that measured 20-ms lag.
* **Resampling group delay:** unchanged 121-tap, 6x Kaiser FIR gives 60/48000 = 1.25 ms per 8↔48 kHz leg, 2.5 ms combined. Compute spent executing the FIR is a separate service-time quantity.
* **Frame accumulation:** RNNoise consumes complete 480-sample / 10-ms frames. The session retains incomplete native frames. Small input chunks do not make this accumulation disappear.
* **Output availability:** bytes become available when `session.process()` returns. All returned samples receive that return timestamp; the harness does not pretend bytes were available before the chunk-level Python interface returned.
* **Compute:** outer `process()` timing includes preprocessing, resampling, frame processing, safeguards and PCM conversion. Model-only adapter service time is measured separately. Session initialization is excluded from sustained-stream/model-only timing and separately recorded; file throughput includes it.
* **API duration:** uploads, request queueing/admission, transport and response generation are not audio algorithmic delay. They are outside the core audio latency metric.

## Controlled arrivals and a paced run

Controlled replay schedules each chunk at the capture time of its last sample. Its completion is `max(chunk_ready, previous_completion) + measured_process_call_duration`. Thus overruns queue subsequent work instead of receiving an unrealistically free CPU. For each returned sample, its original capture timestamp is subtracted from that completion. The raw event records include readiness, completion, source-output index, output length, call compute and EOS status. All per-sample distributions are computed from those events, not from request time or the duration of a fast offline loop.

The harness also performs a separate real wall-clock run with scheduled 10-ms arrivals. Sleep/scheduler lateness and measured call execution affect observed completion in that run. It is an actual paced software measurement, not a capture-device/acoustic round-trip or network test. EOS latency is recorded separately from live output; neither the tail samples nor their processing time are silently removed from evidence.

Known-delay injected engines prove output cannot appear before the needed chunks arrive, even after waveform delay trimming. Actual RNNoise checks cover 2.5, 5, 10 and 20 ms input chunks. Existing English speech plus synthetic noise gives zero residual correlation lag after the existing compensation; deterministic excitation checks are technical timing/alignment fixtures, not speech intelligibility data. No additional correlation shift is applied to obtain a lower latency result.

## Components, overlap and classification

For the tested fixed chunk sizes, each chunk size divides the native frame duration or is its multiple. Frame/chunk batching therefore has a structural bound `max(frame_interval, caller_chunk_duration)`. The fixed signal delay is 22.5 ms, so these structural estimates are 32.5 ms for 2.5/5/10-ms chunks and 42.5 ms for 20-ms chunks, **before compute**. Arbitrary varying chunk partitions have a looser conservative estimate; metadata identifies that case separately. Scheduling and compute have no hard upper bound established here.

This is the demonstrated overlap between caller chunk acquisition and frame filling in this specific fixed feed pattern; it is not evidence that RNNoise's separate waveform delay disappears. The observed roughly 34-ms live-output maxima for small chunks confirm genuine buffering beyond the 22.5-ms signal alignment. No justified overlap was found that makes the current pipeline meet the 30-ms total target.

The legacy `worst_case_added_ms_excluding_compute` field remains for compatibility and now states its frame-aligned-feed assumption. Its name must not be treated as a universal caller/scheduler bound. New fields mark caller batching assumptions, a looser arbitrary-partition estimate, and absence of a hard guarantee. Detailed causal measurements state the actual chunk size and arrival method.

`evaluation/benchmark.py` classifies the strict **maximum observed live capture-to-output delay <30 ms** criterion only when alignment is verified and enhancement did not fall back. Missing/unverified results are `Pending verification`; values >=30 ms are `Not achieved`; lower values can be `Achieved` for that finite run only. Median or P95 compute cannot establish a hard worst-case guarantee. The legacy structural-plus-P95 field is retained but labeled an empirical estimate and is not the acceptance classifier.

## Reproduction

```powershell
.venv\Scripts\python.exe -m pytest tests/test_latency.py -q
.venv\Scripts\python.exe scripts/phase2_benchmark.py
.venv\Scripts\python.exe cli.py benchmark --input samples/development_noisy.wav --model rnnoise --repeats 2 --report reports/phase2/local_benchmark
```

The paired script reads original source from commit `0f7ca635688934eb97bcedd70787f1019e6ebfc7`; use the existing repository or restore the delivered Git bundle. It changes no Git history while measuring. Same input, verified native binary, settings, affinity, thread limits, warmup and alternating repeat order are used. Baseline code selects the same native file explicitly because its old provider distribution has been removed; file initialization comparisons can include this asset-resolution difference. Sustained-stream and same-boundary model-only results help separate that limitation.

All conclusions are bounded by the short English-digit development fixture and Windows runtime. New models, frame/delay configurations, server OS, device/network transport and production load require new verification.


## Final Phase 3 handoff

Current implementation/evidence supersedes historical counts/timings above: [final implementation](../FINAL_IMPLEMENTATION_REPORT.md), [acceptance](../reports/FINAL_ACCEPTANCE_REPORT.md), [benchmark](../reports/FINAL_BENCHMARK_REPORT.md), [team handoff](../handoff/README.md). Final suite 106 passed,0 failures/errors/skips; actual HTTP and both neural engines verified. Strict 30 ms not achieved; representative/official WER, actual supplier model/ASR and Linux execution pending. RNNoiseweight rights remain unresolved. [Final investigation](../reports/final/LATENCY_AND_LICENSING.md) and [dependency/security review](../reports/final/SECURITY_AND_DEPENDENCIES.md) record current primary-source checks, patchedAPIdependencies and exact limitations. Use the new handoff paired evaluator for JSON/CSV/Markdown; the legacy JSON-list evaluator remains compatible.

## Latency rescue update — 2026-11-28

The new[rescue report](../reports/LATENCY_RESCUE_REPORT.md) supersedes the old strict30ms-not-achieved conclusion for **explicit legacy10ms development profile only**; auto/default modern remains above30ms. Primary capture completion→actual output return is unchanged. v2uses integerperf_counter_ns, intended/actual arrival and return, absolute deadlines, sleep overshoot, previous-return backlog, between-call harness, observedGC and adapter/resampler/other durations. Large sample statistics are computed aftertimed replay. Secondary actual-source-chunk arrival metric never replaces primarycapture latency. All event data/percentiles/repeats, including late2.5ms and20ms failures, remain. Known-delay and injected25ms lateness oracles retain positive delays in the primary metric. No global timer manipulation, GC disabling, spin, warm-state carryover or extra offline waveform shift is used. Read comparison/runtime/profile conditions before claiming local acceptance; finite maxima do not guarantee production/network/device worst cases.
