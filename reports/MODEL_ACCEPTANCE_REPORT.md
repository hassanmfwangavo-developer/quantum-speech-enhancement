## Final focused CPU pass — December 4, 2026

Retained only a float32 grouped-convolution matrix kernel. The predeclared 10.7625-second full-stream confirmation improved 2.249× → 2.361× (4.99% geometric paired gain), with all three pairs improving. Short-fixture results were mixed and are preserved; this is not an unconditional gain. **5× remains unmet.** New short-fixture maxima are 49.676 ms controlled and 84.855 ms paced; supplier algorithmic latency remains 40 ms and under 30 ms fails. Original weights, lookahead, all 25 starting commits and all 145 existing tests are preserved. Final suite: **155 passed**.

Preallocated ring/input/state and copy-elision trials were rejected after a negative isolated ablation. Native waveform error remains below 8e-9; 60-second output was byte-identical to baseline with fixed state and flat sampled RSS. Real localhost API/CLI and offline public-digit streaming ASR checks passed. The Run B and frozen sim_v1/dev workflows are prepared, but actual Run B/data/production-ASR/representative acceptance remain pending. Five official QI clips were not accessed. Full measurements and every repeat are in the latest CPU performance report; earlier results below are historical.

[Full CPU report](CPU_PERFORMANCE_OPTIMIZATION_REPORT.md).

<!-- CPU_PERFORMANCE_PASS_END -->

# Model acceptance — December 4, 2026

**No candidate is fully accepted.** Genuine current-ft_v1 CPU streaming is implemented and verified. Latency and full-stream throughput fail the original targets; representative recognition, business-detail safety, rights and final QI evaluation remain pending. `model_optimization/acceptance.json` records the unchanged strict gates without treating missing evidence as success.

| Requirement | Current evidence | Status |
|---|---|---|
| Actual CPU neural inference | Restricted strict checkpoint load and actual incremental output | Verified |
| Persistent streaming state | STFT/ISTFT, three GRUs, convolutions, normalization, DF history and FIR phase | Verified |
| Isolated sessions / exact flush | Real CPU regression cases, including short/partial/irregular chunks | Verified |
| Strictly under 30 ms | 47.360 ms dedicated controlled max; 52.945 ms paced; separate benchmark outlier retained | Failed |
| At least 5× one-core full stream | 2.603× | Failed |
| At least 20% relative WER reduction | Best observed tiny heldout diagnostic is modern RNNoise at 10%; current ft_v1 file gives 0% | Not achieved; representative evaluation pending |
| Clean WER increase at most 1 pp | Fixed LA2 attenuation 10 file diagnostic: 0 pp combined; frozen adaptive contender: +5.128 pp | Preliminary only; adaptive rejected |
| At least 15 pp business-detail gain | Token recall proxy only, no annotated business labels | Pending |
| Swahili, English and natural mixed speech | Eight public read-speech clips, no mixed speech | Pending representative acceptance |
| No official tuning / one final evaluation | Five final QI clips not accessed; final configuration not selected | Boundary preserved; final evaluation pending |
| Model/data commercial rights | Fine-tuned provenance declaration and RNNoise weight clarification outstanding | Pending |

1. Supplier `sim_v1/dev` local path and manifest are unavailable. Metadata-only Drive searches for `sim_v1` and related `sim` folders returned no accessible matches; no dataset was downloaded or guessed.
2. Wilson must confirm the production ASR, whether the official comparator is raw audio or original DeepFilterNet3, and whether 30 ms applies to the model or complete pipeline. Original acceptance thresholds remain unchanged.
3. Claverfred owns zero-lookahead Run B and ONNX export. No competing GPU training or ONNX job was launched. A trained low-latency checkpoint and supplier sequential vectors remain pending.
4. Representative Swahili/English/code-switching transcripts, actual soft speech, business-detail annotations and fluent listening review are unavailable. New streaming-path WER has not been measured on representative data; file-diagnostic scores are not assigned to it.
5. Exact ft_v1 training-data/model redistribution and commercial-use declarations, plus existing RNNoise weight-rights issues, need owner review. No model binary is distributed.
6. Linux, production server load, live telephone/device transport, authentication and production ASR integration remain unverified. No OS temperature sensor guarantee or hard real-time bound is claimed.

The original raw-WER relative-reduction gate, clean-speech guard and other requirements remain in force. Comparisons against original DF3 are explicitly separate; neither the supplier's reported Whisper difficulty nor a tiny public diagnostic changes the acceptance population or threshold. Freeze all identities and evaluation settings before the single final QI evaluation. Do not run final clips now to fill missing development evidence.
