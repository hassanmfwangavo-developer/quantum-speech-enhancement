# Before-and-after CPU and causal latency comparison

Primary evidence: `paired_benchmark.json` and every timestamp event in `paired_causal_events.csv`. The intermediate run remains in `paired_benchmark_round1.json`/CSV. Original Phase 1 evidence under `reports/` is unchanged. Fresh initial Phase 2 baseline: `baseline_benchmark.json` plus original 46-test run. No result was discarded because it missed a target.

## Environment and fair comparison

Windows-10-10.0.26200-SP0, Python 3.11.9, AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD; six physical/twelve logical CPUs, about 16 GB RAM. Affinity verified on [0]; OMP/OpenBLAS/MKL/Rayon all 1. This restricts work to one allowed logical CPU, not an exclusive physical-core reservation. Same 2.690625-s / 21,525-sample English-digit/synthetic-noise fixture, native binary, wet=0.8, fixed gain=0 dB, high-pass=40 Hz, one warmup each and three alternating-order repeats. File initialization is included; stream/model-only initialization is excluded.

The baseline is actual source loaded read-only from Git commit `0f7ca635688934eb97bcedd70787f1019e6ebfc7`; current and legacy code use the same verified native file. The removed provider distribution makes legacy asset lookup take its explicit-path compatibility branch, so initialization comparisons include that provisioning difference. No multicore result is used for the one-core criterion.

| Metric | Original Git source | Phase 2 | Interpretation |
|---|---:|---:|---|
| File throughput | 6.8999x | 7.4627x | 8.16% observed gain |
| File real-time factor | 0.144930 | 0.134000 | measured whole pipeline including initialization |
| Sustained streaming throughput | 6.7070x | 7.8209x | 16.61% observed gain |
| Streaming real-time factor | 0.149099 | 0.127863 | measured 10-ms calls plus EOS, excluding initialization |
| Model-adapter-only mean | 0.8672 ms | 0.8762 ms | **No demonstrated model-only speedup**; same call boundary |
| Max sampled process RSS | 99,840,000 bytes | 99,938,304 bytes | includes interpreter/imports/native libraries; not high-water/native allocation proof |
| Aligned development SNR | 8.426170 dB | 8.426155 dB | tiny English fixture only |
| SI-SDR | 7.773354 dB | 7.773335 dB | sample-aligned, scale fit; no WER claim |
| Output samples / clipping rate | 21,525 / 0.0 | 21,525 / 0.0 | 8 kHz mono PCM16 |

Resampling-only speedups across 2.5/5/10/20-ms calls: 2.081x, 2.061x, 2.084x, 2.185x. FIR design/length/cutoff are unchanged; coefficient/arithmetic rounding uses float32. Max paired FIR output difference 2.09e-07; whole neural output max difference 0.0000305176 (one PCM16 LSB). Anti-alias, partition/phase and duration checks pass. No shorter FIR was adopted to improve the reported latency.

## Processing duration versus causal output availability

All times below are milliseconds. Model/FIR and structural batching terms are **derived**, call P50/P95/P99 and causal timing are **measured**. Structural + P95 is an **estimate**, not a hard worst-case bound. Causal columns subtract source sample capture completion from actual or controlled completion of `process()`, retaining real frame/caller buffering. Caller chunk-ready-to-output distributions and EOS samples are also retained in JSON.

| Implementation | Chunk | Model + FIR | Max fixed-feed batching | Call P50 | Call P95 | Call P99 | Structural before compute | Estimate + P95 | Causal P50 | Causal P95 | Causal max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original Git source | 2.5 | 20 + 2.5 | 10 | 0.153 | 1.385 | 2.135 | 32.500 | 33.885 | 28.694 | 33.196 | 35.026 |
| Original Git source | 5 | 20 + 2.5 | 10 | 0.649 | 1.391 | 1.797 | 32.500 | 33.891 | 28.536 | 33.042 | 34.468 |
| Original Git source | 10 | 20 + 2.5 | 10 | 1.195 | 1.703 | 2.260 | 32.500 | 34.203 | 28.690 | 33.188 | 34.944 |
| Original Git source | 20 | 20 + 2.5 | 20 | 2.335 | 2.650 | 2.957 | 42.500 | 45.150 | 34.700 | 43.734 | 45.442 |
| Phase 2 | 2.5 | 20 + 2.5 | 10 | 0.118 | 1.203 | 1.354 | 32.500 | 33.703 | 28.585 | 33.088 | 33.880 |
| Phase 2 | 5 | 20 + 2.5 | 10 | 0.316 | 1.297 | 1.464 | 32.500 | 33.797 | 28.551 | 33.053 | 33.973 |
| Phase 2 | 10 | 20 + 2.5 | 10 | 1.160 | 1.367 | 1.575 | 32.500 | 33.867 | 28.612 | 33.114 | 34.108 |
| Phase 2 | 20 | 20 + 2.5 | 20 | 2.152 | 2.505 | 2.988 | 42.500 | 45.005 | 34.569 | 43.603 | 45.791 |

The separate real wall-clock paced Phase 2 10-ms run observed maximum live latency **35.5234 ms**. Its initialization is recorded separately; scheduler lateness affects the measured return times. This is software output availability, not an acoustic/device/network round trip. Residual correlation lag was zero in the public-fixture comparisons. Independent known-delay tests demonstrate the timestamp/index bookkeeping without relying on neural speech quality.

**Latency <30 ms: Not achieved.** Native waveform delay and frame accumulation were not found to overlap in a way that removes the genuine extra buffering. Signal trimming only restores alignment/count; it does not alter availability timestamps. Caller acquisition and frame filling overlap for the tested commensurate fixed chunk sizes, giving max(frame,chunk), not a second full acquisition sum. Arbitrary caller timing needs its own looser estimate/measurement. No inference/P95 number is relabeled as a hard guarantee.

**>=5x one-core file and streaming: Achieved for the primary finite run.** Environmental variability is material: historical Phase 1 reported 5.1304x; the fresh initial baseline was 8.3328x; paired legacy results varied to 6.8999x. The intermediate implementation/run measured file ratio 1.1070x and stream ratio 0.9989x; the final ratio is 1.0816/1.1661. Do not attribute cross-time absolute differences entirely to optimization or promise the final percentage under all loads.

Within-stream denoiser timer semantics were corrected to exclude fallback/postprocessing and include adapter conversion. Older internal timers included validation/safeguard work, so they are not used to claim a native-model-only gain. Outer file/stream/call boundaries and the separate model-only experiment provide the comparable measurements.

Reproduce: `.venv\Scripts\python.exe scripts/phase2_benchmark.py` from the Git repository or restored bundle. Short workloads only. CLI integrated benchmark also executed (`cli_benchmark.*`), using the corrected classifier and writing causal CSV. Hardware temperature, production concurrency, Linux runtime, representative multilingual speech and startup ASR acceptance remain unverified.
