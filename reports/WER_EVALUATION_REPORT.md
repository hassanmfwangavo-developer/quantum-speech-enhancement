## Final focused CPU pass — December 4, 2026

Retained only a float32 grouped-convolution matrix kernel. The predeclared 10.7625-second full-stream confirmation improved 2.249× → 2.361× (4.99% geometric paired gain), with all three pairs improving. Short-fixture results were mixed and are preserved; this is not an unconditional gain. **5× remains unmet.** New short-fixture maxima are 49.676 ms controlled and 84.855 ms paced; supplier algorithmic latency remains 40 ms and under 30 ms fails. Original weights, lookahead, all 25 starting commits and all 145 existing tests are preserved. Final suite: **155 passed**.

Preallocated ring/input/state and copy-elision trials were rejected after a negative isolated ablation. Native waveform error remains below 8e-9; 60-second output was byte-identical to baseline with fixed state and flat sampled RSS. Real localhost API/CLI and offline public-digit streaming ASR checks passed. The Run B and frozen sim_v1/dev workflows are prepared, but actual Run B/data/production-ASR/representative acceptance remain pending. Five official QI clips were not accessed. Full measurements and every repeat are in the latest CPU performance report; earlier results below are historical.

[Full CPU report](CPU_PERFORMANCE_OPTIMIZATION_REPORT.md).

<!-- CPU_PERFORMANCE_PASS_END -->

# WER evaluation — December 4, 2026

These are preliminary development diagnostics, not representative multilingual acceptance or Quantum final evaluation. No official QI recording was accessed or used for tuning.

## Data and reproducibility

The approved public-digit diagnostic completed 69 profile/condition comparisons. Its three concatenated FSDD digits (one speaker, reference `zero one two`, 2.690625 seconds) cannot establish multilingual quality. Raw noisy WER was 0%; a relative reduction is undefined. Literal word normalization treats `0 1 2` differently from spoken-word spelling. The original literal WER is retained; separately labeled post-hoc digit-equivalent scores are diagnostic only and never used for acceptance. All three clips were explored; no untouched digit holdout is claimed.

The separately approved Google FLEURS diagnostic completed 144 comparisons: nine predeclared profiles × eight clips × clean/noisy conditions. Four Swahili and four English clips, 3,790,544 bytes total, were kept outside Git. First two published eligible clips per language formed development tune; the next two formed heldout development. The split was frozen before recognition, is utterance-disjoint, and is not demonstrated speaker-disjoint. The tune split has 65 reference words; heldout has only 39 words across four utterances (21 Swahili, 18 English). This is read speech, with no natural mixed-language or telephone/business coverage.

Publisher: Google FLEURS, Conneau et al. (2022), CC BY 4.0, [dataset card](https://huggingface.co/datasets/google/fleurs), pinned revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`. Exact clip hashes and attribution are in `model_optimization/fleurs_provenance.json`. Full public references/hypotheses remain in ignored local work; recordings are excluded from Git and delivery. The existing recording guide and transcript templates are in `data/recording_kit` for future consented mixed-language collection.

Every system received identical 8 kHz mono arrays and a fixed per-clip traffic-noise realization at 5 dB. Baseline pipelines retain their native PCM conversion; supplier diagnostics use its float32 file interface. ASR was identical across systems: pinned multilingual faster-whisper small, CPU/int8, one thread/worker, beam 5, no VAD, no previous-text conditioning, supplier default temperature fallback, and the published language per clip. ASR artifacts and hashes are in `model_optimization/asr_artifacts.json`. This ASR is not confirmed as Quantum's production recognizer. Claverfred's approximately 87% clean-Swahili WER is supplier-reported, not reproduced or substituted for our measured population.

WER is uncapped corpus (substitutions + deletions + insertions) / reference words, not an average of per-clip WERs. Combined WER sums counts across languages. Relative improvement is (raw WER − candidate WER) / raw WER. CER and keyword proxies are additional diagnostics, not replacements for WER or annotated business accuracy.

## Heldout noisy speech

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


## Heldout clean speech

| Profile | Swahili WER % | English WER % | Combined WER % | Relative reduction vs raw % | Combined CER % | Word errors / reference words |
|---|---:|---:|---:|---:|---:|---|
| raw | 61.905 | 33.333 | 48.718 | 0.000 | 16.832 | 19 / 39 |
| rnnoise | 61.905 | 33.333 | 48.718 | 0.000 | 17.822 | 19 / 39 |
| rnnoise_legacy | 61.905 | 33.333 | 48.718 | 0.000 | 16.337 | 19 / 39 |
| deepfilter | 61.905 | 38.889 | 51.282 | -5.263 | 21.287 | 20 / 39 |
| ft_v1_la2_atten10 | 61.905 | 33.333 | 48.718 | 0.000 | 19.307 | 19 / 39 |
| ft_v1_la2_atten12 | 61.905 | 38.889 | 51.282 | -5.263 | 17.822 | 20 / 39 |
| ft_v1_la1_atten10 | 66.667 | 33.333 | 51.282 | -5.263 | 19.802 | 20 / 39 |
| ft_v1_la0_atten10 | 57.143 | 38.889 | 48.718 | 0.000 | 22.772 | 19 / 39 |
| adaptive_quiet_only | 61.905 | 44.444 | 53.846 | -10.526 | 18.812 | 21 / 39 |


## Selection and interpretation

The frozen tune contender was `adaptive_quiet_only`, tied with ft_v1 LA2 attenuation 12 at 52.308% tune WER; raw was also 52.308%. A deterministic name tie-break is not evidence of a uniquely stronger model. On heldout speech that contender produced no noisy-WER gain and worsened clean WER by 5.128 pp. It is not selected for deployment.

Modern RNNoise was the best observed heldout diagnostic: 46.154% versus raw 51.282%, a 10% relative reduction. Legacy RNNoise achieved 5%. Neither reaches the unchanged 20% target, and choosing after inspecting this tiny heldout set does not create an independent acceptance result. Current ft_v1 LA2 attenuation 10 achieved 51.282%, giving 0% relative reduction against raw. Original DF3 was also 51.282%; that separate comparator gives the same 0% for ft_v1 on these four utterances, not confirmation of Wilson's intended baseline.

File throughput, signal preservation, complete counts and per-clip outcomes are in `model_optimization/fleurs_results.json` and `multilingual_counts.csv`. Keyword token recall is a proxy; a 15 pp improvement in business-detail accuracy is pending real annotations. No subjective listening claim is made. The new causal streaming path has native numerical equivalence evidence, but its resampling/preprocessing differs from this file diagnostic: streaming WER remains pending suitable development data.
