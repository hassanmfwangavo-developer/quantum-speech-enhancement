## Final focused CPU pass — December 4, 2026

Retained only a float32 grouped-convolution matrix kernel. The predeclared 10.7625-second full-stream confirmation improved 2.249× → 2.361× (4.99% geometric paired gain), with all three pairs improving. Short-fixture results were mixed and are preserved; this is not an unconditional gain. **5× remains unmet.** New short-fixture maxima are 49.676 ms controlled and 84.855 ms paced; supplier algorithmic latency remains 40 ms and under 30 ms fails. Original weights, lookahead, all 25 starting commits and all 145 existing tests are preserved. Final suite: **155 passed**.

Preallocated ring/input/state and copy-elision trials were rejected after a negative isolated ablation. Native waveform error remains below 8e-9; 60-second output was byte-identical to baseline with fixed state and flat sampled RSS. Real localhost API/CLI and offline public-digit streaming ASR checks passed. The Run B and frozen sim_v1/dev workflows are prepared, but actual Run B/data/production-ASR/representative acceptance remain pending. Five official QI clips were not accessed. Full measurements and every repeat are in the latest CPU performance report; earlier results below are historical.

[Full CPU report](CPU_PERFORMANCE_OPTIMIZATION_REPORT.md).

<!-- CPU_PERFORMANCE_PASS_END -->

# Model comparison — December 4, 2026

These are preliminary development diagnostics, not representative multilingual acceptance or Quantum final evaluation. No official QI recording was accessed or used for tuning.

## Preliminary heldout recognition and signal results

| Profile | Swahili WER % | English WER % | Combined WER % | Relative reduction vs raw % | Combined CER % | Word errors / reference words |
|---|---:|---:|---:|---:|---:|---|
| raw | 66.667 | 33.333 | 51.282 | 0.000 | 19.802 | 20 / 39 |
| rnnoise | 57.143 | 33.333 | 46.154 | 10.000 | 21.287 | 18 / 39 |
| rnnoise_legacy | 61.905 | 33.333 | 48.718 | 5.000 | 20.792 | 19 / 39 |
| deepfilter | 66.667 | 33.333 | 51.282 | 0.000 | 23.267 | 20 / 39 |
| ft_v1_la2_atten10 | 66.667 | 33.333 | 51.282 | 0.000 | 19.802 | 20 / 39 |
| ft_v1_la2_atten12 | 66.667 | 33.333 | 51.282 | 0.000 | 23.267 | 20 / 39 |
| ft_v1_la1_atten10 | 71.429 | 33.333 | 53.846 | -5.000 | 23.267 | 21 / 39 |
| ft_v1_la0_atten10 | 76.190 | 38.889 | 58.974 | -15.000 | 24.257 | 23 / 39 |
| adaptive_quiet_only | 66.667 | 33.333 | 51.282 | 0.000 | 21.287 | 20 / 39 |


| Profile | Heldout noisy file throughput × | Mean SNR dB | Mean SI-SDR dB | Clean WER delta pp | Max clipping fraction |
|---|---:|---:|---:|---:|---:|
| raw | Pending | 5.000 | 4.965 | 0.000 | 0.0 |
| rnnoise | 8.654 | 8.435 | 7.747 | 0.000 | 0.0 |
| rnnoise_legacy | 29.666 | 8.194 | 7.465 | 0.000 | 0.0 |
| deepfilter | 5.605 | 4.837 | 6.427 | 2.564 | 0.0 |
| ft_v1_la2_atten10 | 16.267 | 7.475 | 7.254 | 0.000 | 0.0 |
| ft_v1_la2_atten12 | 13.619 | 7.179 | 7.090 | 2.564 | 0.0 |
| ft_v1_la1_atten10 | 15.916 | 1.050 | -5.542 | 2.564 | 0.0 |
| ft_v1_la0_atten10 | 15.354 | 1.619 | -3.412 | 0.000 | 0.0 |
| adaptive_quiet_only | 14.051 | 6.603 | 5.774 | 5.128 | 0.0 |


Throughput in this table is the measured file-service scope recorded per row: existing baseline pipeline initialization is included; supplied models were preloaded and timed separately. It is not steady live-stream throughput or end-to-end ASR throughput. No raw bypass service rate was measured. Preserve these distinctions when comparing costs.

## Digits attenuation sweep

| Digit profile | SNR dB | SI-SDR dB | Literal WER % | STOI |
|---|---:|---:|---:|---:|
| ft_v1_la2_atten1 | 5.871 | 5.738 | 0.000 | 0.823 |
| ft_v1_la2_atten3 | 7.414 | 6.963 | 0.000 | 0.833 |
| ft_v1_la2_atten5 | 8.583 | 8.006 | 0.000 | 0.841 |
| ft_v1_la2_atten7 | 9.340 | 8.805 | 0.000 | 0.847 |
| ft_v1_la2_atten10 | 9.832 | 9.513 | 0.000 | 0.853 |
| ft_v1_la2_atten12 | 9.885 | 9.712 | 0.000 | 0.856 |
| ft_v1_la2_atten15 | 9.778 | 9.758 | 0.000 | 0.858 |
| ft_v1_la2_atten20 | 9.487 | 9.566 | 0.000 | 0.860 |
| ft_v1_la2_attenunrestricted | 8.899 | 8.956 | 100.000 | 0.862 |


LA2 attenuation 12 had the highest diagnostic digit SNR (9.885 dB), closely followed by attenuation 10 (9.832 dB). This is not a WER-based or representative production selection. Unrestricted enhancement is attenuation `None` or 0; raw bypass is separate. Configuration-only LA1 and LA0 copies used identical checkpoint bytes and showed digit SNR 0.118 and 1.488 dB, with 10/20 ms residual lag. They are not properly trained low-lookahead models and were not adopted. The combined adaptive ablation reduced digit noisy SNR to about 3.317 dB; quiet-only remained a preliminary contender and then failed heldout clean-WER safety.

## Current infrastructure decision

Keep modern RNNoise as the default and preserve all existing RNNoise profiles. The new explicit `deepfilter_ft_v1_streaming` profile implements genuine stateful current-model inference for integration development. It is not selected as an accepted quality/latency replacement. Its full one-core sustained rate is 2.603×; the eager reference was 1.177×. The original supplier preloaded file model measured 17.448×, and the cached file worker measured 16.071× warm; these are distinct execution modes.

Use `sim_v1/dev` for the next parameter selection. Preserve original ft_v1, coordinate Claverfred's Run B/ONNX artifacts, freeze a final candidate only after development selection, and evaluate the five locked QI clips once. No final candidate has been frozen for that evaluation.
