## Final focused CPU pass — December 4, 2026

Retained only a float32 grouped-convolution matrix kernel. The predeclared 10.7625-second full-stream confirmation improved 2.249× → 2.361× (4.99% geometric paired gain), with all three pairs improving. Short-fixture results were mixed and are preserved; this is not an unconditional gain. **5× remains unmet.** New short-fixture maxima are 49.676 ms controlled and 84.855 ms paced; supplier algorithmic latency remains 40 ms and under 30 ms fails. Original weights, lookahead, all 25 starting commits and all 145 existing tests are preserved. Final suite: **155 passed**.

Preallocated ring/input/state and copy-elision trials were rejected after a negative isolated ablation. Native waveform error remains below 8e-9; 60-second output was byte-identical to baseline with fixed state and flat sampled RSS. Real localhost API/CLI and offline public-digit streaming ASR checks passed. The Run B and frozen sim_v1/dev workflows are prepared, but actual Run B/data/production-ASR/representative acceptance remain pending. Five official QI clips were not accessed. Full measurements and every repeat are in the latest CPU performance report; earlier results below are historical.

[Full CPU report](CPU_PERFORMANCE_OPTIMIZATION_REPORT.md).

<!-- CPU_PERFORMANCE_PASS_END -->

# Model optimization and streaming implementation — December 4, 2026

## Outcome and revised priority

Implemented genuine current-ft_v1 streaming with 10 ms callers on `feature/model-streaming-optimization`. Preserved the original model and all pre-existing work. The branch was created from `7957dad8705b4a6a55128110cd294bca9d1e1a02` with all 23 prior commits and existing uncommitted experiments carried forward. No reset, discard, supplier-branch modification, remote fetch, merge or push was performed for this update. Local delivery commit identities are recorded separately after commit creation to avoid a self-referential report.

The active priority is CPU streaming infrastructure. Claverfred owns zero-lookahead GPU Run B and ONNX export. No competing training/export job ran. Earlier optional WER-aware training/notebook preparations are preserved under `experiments` as inactive coordination material, not completed training; guarded dry-run/static checks do not establish a full Colab run or visual validation.

## Original assets and safe execution

| Asset | SHA256 |
|---|---|
| Original ft_v1 config.ini | `415eb925d44990d938fb739f514aa3662c1ec0ea836cff044fa1291b82cb4290` |
| Original model_126.ckpt.best | `a03e501454f8cbf8b2c10a987a0b94ede2be217e2f9ccf52d20d121583cade32` |

Both original hashes remain unchanged. The checkpoint contains 133 tensors / 2,167,969 values; the instantiated model has 2,135,484 parameters. Loading uses patched CPU PyTorch 2.7.1+cpu, `weights_only=True`, CPU map location and a complete strict state dictionary. There is no unrestricted pickle retry, GPU package, model upload or official-audio use. Supplier source is extracted byte-for-byte from local revision `979f505426141ac60fca9138f305f91a63159237`, with manifest hashes and attribution.

## Streaming implementation evidence

The adapter retains analysis/synthesis overlap, GRU hidden state, temporal-convolution context, normalization means and five-frame deep-filter context. It honors current feature/DF lookahead rather than forcing it to zero. The existing causal FIR resamplers retain phase/history per session. Reset and EOS flushing are explicit; bounded state replaces growing replay. One-frame TorchScript has explicit temporal tensor inputs/outputs; immutable graphs may be shared while caller states remain isolated. Float32 vectorized grouped operations improve full stream throughput from 1.177× to 2.603× without changing checkpoint bytes.

Native oracle maximum waveform error: 7.45058059692e-09. Actual CLI and localhost HTTP enhancement/benchmark, output format, byte equality and offline inference passed. Full regression: **145 passed, 0 failed/errors/skipped**, with two warnings (`audioop` deprecation and torchaudio metadata import). The new source, machine evidence and reproducible commands are linked from `docs/STATEFUL_STREAMING_GUIDE.md`. Current delay/throughput still fail acceptance; see `LATENCY_VERIFICATION_REPORT.md`.

## Completed authorized diagnostics

Completed the 69-row public-digit attenuation/lookahead/adaptive comparison and 144-row bounded FLEURS comparison. The raw digit baseline has zero noisy WER; digit spelling variation is reported separately without replacing literal WER. FLEURS uses real publisher transcripts, deterministic noise and identical ASR settings, with language-specific and combined results. The strongest observed tiny heldout result was modern RNNoise, 10% relative WER reduction, below 20%. No current ft_v1 quality replacement or official final candidate is selected. New streaming WER remains pending representative development data.

Runtime/ASR artifact bodies totaled 780,191,782 bytes within the approved 900 MB plan; small source lookups were additional bounded metadata/source reads. Separately approved FLEURS clips totaled 3,790,544 bytes under 10 MB. No Common Voice archive, `sim_v1` dataset, official QI recording or additional model was downloaded. Downloaded recordings, ASR/model binaries, environments and temporary audio stay outside Git and delivery. Attributed small FSDD-derived previews remain under `samples` with their existing CC BY-SA manifest.

## Dependencies and compatibility

The main environment remains unchanged and both main/isolated `pip check` passed. Isolated Python 3.11.9 uses PyTorch/torchaudio 2.7.1+cpu, DeepFilterNet/DeepFilterLib 0.5.6, NumPy 1.26.4, SciPy 1.14.1, faster-whisper 1.2.1, CTranslate2 4.9.1 and ORT 1.32.0. Exact tested pins are in `requirements-model-optimization.txt`; installed metadata is recorded in `model_optimization/dependency_environment.json`. DeepFilterLib 0.5.6 wheel availability constrains the tested Python/platform combination. The pinned old DF import emits a torchaudio warning but actual inference works. `audioop` prevents assuming Python 3.13 support. Main requirements intentionally do not add heavy PyTorch; an unprepared main runtime reports the streaming profile unavailable.

Current `.pth` reuse is local convenience, not a portable environment. A clean machine needs a fresh isolated environment, platform-compatible CPU wheels, approved original assets and pinned supplier source. No Linux execution, PESQ binary/compiler setup, unrestricted dependency security clearance or production resource guarantee is claimed.

## Remaining blockers and responsibilities

1. Supplier `sim_v1/dev` local path and manifest are unavailable. Metadata-only Drive searches for `sim_v1` and related `sim` folders returned no accessible matches; no dataset was downloaded or guessed.
2. Wilson must confirm the production ASR, whether the official comparator is raw audio or original DeepFilterNet3, and whether 30 ms applies to the model or complete pipeline. Original acceptance thresholds remain unchanged.
3. Claverfred owns zero-lookahead Run B and ONNX export. No competing GPU training or ONNX job was launched. A trained low-latency checkpoint and supplier sequential vectors remain pending.
4. Representative Swahili/English/code-switching transcripts, actual soft speech, business-detail annotations and fluent listening review are unavailable. New streaming-path WER has not been measured on representative data; file-diagnostic scores are not assigned to it.
5. Exact ft_v1 training-data/model redistribution and commercial-use declarations, plus existing RNNoise weight-rights issues, need owner review. No model binary is distributed.
6. Linux, production server load, live telephone/device transport, authentication and production ASR integration remain unverified. No OS temperature sensor guarantee or hard real-time bound is claimed.

Further speech-dependent optimization uses `sim_v1/dev` after access is established. Preserve the original acceptance requirements. Keep final QI clips locked until development selection and all configuration/ASR identities are frozen. The December 8 handoff prioritizes a working reusable streaming API with honest limits.
