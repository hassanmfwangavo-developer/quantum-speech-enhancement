# Actual CPU benchmark — 27 November 2026

| Item | Measured or explicitly derived result |
|---|---|
| Input | Three public English digit clips with silence and synthetic traffic-like noise, 2.690625 s |
| Runtime | RNNoise / pyrnnoise 0.4.6 native C library, CPU only |
| Environment | Windows-10-10.0.26200-SP0, Python 3.11.9 |
| Hardware identifier | AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD; 6 physical / 12 logical cores; 16,442,781,696 bytes system RAM |
| Thread configuration | OMP/OpenBLAS/MKL/Rayon = 1; CPU affinity verified on logical core 0, restored afterward |
| Workload | One warmup excluded, 2 measured repeats; 80-sample / 10-ms input calls; no real-time sleeping |
| Whole-file processing mean | 0.524447 s, including session initialization |
| Real-time factor / throughput | 0.194916 / 5.1304x |
| Per-frame native inference mean | 1.3990 ms |
| Streaming call mean / median | 1.8745 / 1.8544 ms |
| Streaming call P95 / P99 | 2.0844 / 2.2326 ms |
| Streaming call min / max | 0.2498 / 2.3886 ms |
| Total resampler compute mean per clip | 0.076161 s (part of compute, not an extra delay term) |
| Model waveform delay | 20 ms, source-derived; native correlation peak verified at 960 samples / 48 kHz |
| Input/output FIR group delays | 1.25 + 1.25 = 2.5 ms, derived from filter lengths |
| Frame accumulation | up to 10 ms with the benchmark's 10-ms feed contract |
| Conservative bound before compute | 32.5 ms |
| Bound plus measured P95 compute | 34.5844 ms |
| Process CPU utilization | 99.44% of one core during measured work |
| Max sampled process RSS | 97,501,184 bytes; not an OS high-water mark |

Throughput target >=5x on one core: **Achieved in this short local run**, with limited margin. Below-30-ms total added latency: **Not achieved**. The fixed 32.5-ms conservative bound already exceeds the target before compute. Reducing Python overhead alone will not solve model/lookahead delay. A smaller-lookahead, independently validated telephone-native model or another verified streaming engine is needed. No hardware temperature was measured.

Components are not double-counted: input/output FIR group delay and native model delay form the fixed signal delay; maximum frame accumulation and measured call compute are added once. Aggregate resampler compute is already included in call timing. This is a model/FIR-derived bound with empirical compute, not a measured acoustic end-to-end distribution or a worst-case compute guarantee. EOS flush, device capture, OS scheduling, network transport, queued API requests and larger caller chunk accumulation are outside this live 10-ms-call estimate.

DeepFilterNet3 file-only comparison on one verified allowed core: 2.6334x, processing 1.021723 s. This includes subprocess launch, embedded-model initialization, native temporary WAV I/O and resampling; no live-stream latency or Python-binding inference timing is claimed. Runtime logs identify model type DeepFilterNet3 and lookahead 2. Compensation removes 1440 samples / 30 ms, but this file adapter provides no streaming acceptance result.

Evidence: `rnnoise_benchmark.json`, `rnnoise_benchmark.csv`, `rnnoise_benchmark.md`, `audio_quality.json`, `model_assets.json`. Reproduce with `scripts/benchmark.ps1`. Linux, sustained call load and production deployment remain unverified.
