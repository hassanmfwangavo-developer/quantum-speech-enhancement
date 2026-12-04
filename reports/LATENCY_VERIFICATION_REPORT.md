## Final focused CPU pass — December 4, 2026

Retained only a float32 grouped-convolution matrix kernel. The predeclared 10.7625-second full-stream confirmation improved 2.249× → 2.361× (4.99% geometric paired gain), with all three pairs improving. Short-fixture results were mixed and are preserved; this is not an unconditional gain. **5× remains unmet.** New short-fixture maxima are 49.676 ms controlled and 84.855 ms paced; supplier algorithmic latency remains 40 ms and under 30 ms fails. Original weights, lookahead, all 25 starting commits and all 145 existing tests are preserved. Final suite: **155 passed**.

Preallocated ring/input/state and copy-elision trials were rejected after a negative isolated ablation. Native waveform error remains below 8e-9; 60-second output was byte-identical to baseline with fixed state and flat sampled RSS. Real localhost API/CLI and offline public-digit streaming ASR checks passed. The Run B and frozen sim_v1/dev workflows are prepared, but actual Run B/data/production-ASR/representative acceptance remain pending. Five official QI clips were not accessed. Full measurements and every repeat are in the latest CPU performance report; earlier results below are historical.

[Full CPU report](CPU_PERFORMANCE_OPTIMIZATION_REPORT.md).

<!-- CPU_PERFORMANCE_PASS_END -->

# Latency verification — December 4, 2026

## Measured streaming result

The current ft_v1 profile is genuinely stateful and CPU-only. It does not meet strictly under 30 ms or the 5× one-core full-stream requirement. Tests use 10 ms telephone caller chunks (80 samples / 160 PCM16 bytes), native 48 kHz/480-sample hops, one verified logical CPU and one PyTorch thread. Current supplier weights retain their two-frame lookahead.

| Quantity | Measured result | Scope |
|---|---:|---|
| Full sustained stream throughput | 2.603× | Three finite repeats; load excluded; session processing and flush included |
| Eager reference sustained stream | 1.177× | Retained first implementation evidence |
| Full file pipeline throughput | 2.279× | Initialization included; ASR excluded |
| Mean native inference adapter | 3.411 ms | One 10 ms native frame |
| Stream-call P95 / max service | 5.368 / 7.356 ms | Execution only, not causal latency |
| Three controlled repeats maximum | 47.360 ms | Source capture completion to process return |
| Three paced repeats maximum | 52.945 ms | Absolute scheduled arrivals, actual wall clock |
| Separate benchmark causal maximum | 62.772 ms | Outlier retained, not replaced by dedicated repeats |

| Run | Clock | P50 ms | P95 ms | P99 ms | Max ms |
|---|---|---:|---:|---:|---:|
| 1 | Controlled | 40.497 | 44.999 | 45.491 | 47.360 |
| 2 | Controlled | 40.379 | 44.881 | 45.330 | 46.928 |
| 3 | Controlled | 40.409 | 44.912 | 45.386 | 47.028 |
| 1 | Paced | 41.632 | 46.136 | 46.737 | 49.009 |
| 2 | Paced | 41.776 | 46.305 | 47.278 | 52.945 |
| 3 | Paced | 41.500 | 46.004 | 46.512 | 47.281 |


The 30-second synthetic persistent stream processed in 10.718 s, excluding load/flush, emitted exactly 240,000 samples after flush, and retained the same state shapes at 100/1,000/3,000 frames. Sampled process RSS was [351088640, 351129600, 351129600] bytes. This is sampled RSS, not OS peak, total parent-plus-file-worker memory, an indefinite-duration bound, or speech-quality evidence.

## Honest delay accounting

Supplier-reported algorithmic latency remains **40 ms**: 20 ms analysis window plus 20 ms feature lookahead. The streaming alignment ring removes a **30 ms waveform lag** (10 ms STFT overlap plus 20 ms retained lookahead) only after waiting for frames. These are different quantities; waveform trimming does not remove causal waiting. Adding the existing two FIR legs contributes 2.5 ms. With one 10 ms frame/caller interval, the pipeline structural estimate is **42.5 ms before compute**, so current ft_v1 cannot satisfy the original under-30-ms pipeline threshold.

No acceptance threshold was changed. Wilson's model-only versus full-pipeline clarification is pending. P50/P95/P99, observed maxima, startup and EOS are separate fields. The controlled clock serializes measured service onto capture timestamps; paced tests use absolute deadlines. No network, audio-device, production load, operating-system deadline or hard worst-case guarantee is claimed.

## CPU optimization and reference equivalence

Float32 vectorized grouped convolution/linear operations and a pure explicit-state TorchScript step reduce dispatch overhead. No quantization, training, checkpoint modification or ONNX export was performed. Native output matches official unmodified batch inference; maximum waveform error across current LA2 and config-only LA0 checks was 7.45058059692e-09. The LA0 check proves interface/scheduling compatibility, not Run B training or quality acceptance. Native oracle setup preserves the supplier's ERB minimum-band configuration; an initial mismatched test-oracle configuration was corrected, not compensated with a waveform shift.

Cached file service is separate: cold 5.684 s, warm 0.167 s, warm 16.071× for 2.690625 s. Actual reuse, forced-exit recovery and identical output passed. This weight cache is not a streaming implementation.

Fresh legacy RNNoise controlled maxima were 23.244/23.208/23.150 ms, while paced repeats were 56.327/26.550/36.251 ms. The current paced maximum fails under 30 ms; the historical November 28 success is not a present unconditional guarantee. Existing raw evidence remains in `model_optimization/existing_baselines.json`.

Reproduce using `scripts/benchmark_supplier_stream.py`, `scripts/compare_streaming_backends.py` and `scripts/verify_stateful_native.py`. Machine results include every repeat, initialization, percentiles, EOS, alignment and bounded-state snapshots. Actual REST benchmark capture is additionally in `handoff/frontend/stateful_streaming/benchmark.json`.
