# Model integration contract for Claverfred

No training/fine-tuning/export or actual supplier model integration was performed. The ONNX adapter is validated with an injected runtime and deliberately fake model bytes only. Deliver an independently licensed, versioned artifact and validation evidence before any claim of real neural ONNX integration.

Required local manifest fields: `name`, `version`, relative `model_path`, **`model_sha256`**, `sample_rate` (8000/16000/48000), integer `frame_size`, integer `delay_samples`, `input_name`, `input_shape`, `output_name`, `output_shape`; `model_type='waveform'`. `models/custom.example.json` contains a zero-hash placeholder, not a loadable/exported model. Supply the actual SHA256, license/provenance and model-version identity.

Waveforms use normalized float32, batch 1, one frame per call; each static input/output shape must contain exactly `frame_size` values. Rank is 1..4, dimensions are positive integers (booleans/floats/dynamic/negative dimensions rejected). Frame/delay must align to integer telephone samples. One frame and declared delay are each capped at one native second; manifest <=64 KiB and single-file model <=100 MB. Model path must remain inside the manifest directory, and artifact hash must match before runtime loading.

`states` contains at most 16 `{input_name, output_name, shape}` entries, total <=1,000,000 float32 values. State names must be unique, distinct from the waveform tensor in their respective direction. State initializes/reset to zero per caller and persists between frames. The adapter validates actual runtime input/output names, static shapes and float32 types against the manifest, checks finite output/state, and commits next-state values only after the entire result is valid. Invalid output does not partially mutate recurrent state.

Execution is CPUExecutionProvider only, intra/inter-op threads both 1. A hash-verified model is passed as bytes; implicit external-weight file resolution is not supported. Activation/graph allocations are not covered by the file/state limits and require actual supplier-model profiling. Runtime initialization/inference errors are explicit; real ORT/model/operator compatibility still needs verification when an artifact exists.

Provide input/output test vectors, expected waveform delay, lookahead/window/hop definitions, reset behavior, end-of-stream zero-drain behavior, gain/normalization and a representative independent validation report. Declared delay is not considered measured just because it appears in a manifest. The pipeline drains delay with zeros and aligns saved output; timing acceptance requires causal availability measurement.

DeepFilterNet spectral encoders/decoders and other feature/STFT models require a dedicated feature-based adapter with all transform/overlap/state defined. They cannot be made waveform models by relabeling a tensor. No automatic exporter or guessed feature extraction is included.

```python
from audio_pipeline import AudioPipeline, PipelineConfig
pipeline = AudioPipeline(PipelineConfig(model='onnx', model_path='models/supplier/manifest.json', fail_safe=False))
```

Install optional CPU ONNX Runtime only when the compatible artifact is supplied; no GPU provider or automatic weight download is used. Register custom frame engines through `Denoiser`/factory contracts, including `sample_rate`, `frame_size`, `delay_samples`, `process_frame`, `reset`, `close` and metadata. Each instance must own independent state.

Acceptance: actual offline CPU inference, hashes/license, finite normalized waveform, shape/state/reset/isolation, exact duration/EOS, anti-alias compatibility, causal timing at supported chunk sizes, resource usage and human/ASR preservation checks. Freeze configuration before Wilson's locked final set. Never train/tune on official evaluation clips. Provider metadata remains `actual_supplier_model_verified=False` until separate real-model acceptance is performed and recorded.


## Final Phase 3 handoff

Current implementation/evidence supersedes historical counts/timings above: [final implementation](../FINAL_IMPLEMENTATION_REPORT.md), [acceptance](../reports/FINAL_ACCEPTANCE_REPORT.md), [benchmark](../reports/FINAL_BENCHMARK_REPORT.md), [team handoff](../handoff/README.md). Final suite 106 passed,0 failures/errors/skips; actual HTTP and both neural engines verified. Strict 30 ms not achieved; representative/official WER, actual supplier model/ASR and Linux execution pending. RNNoiseweight rights remain unresolved. [Final investigation](../reports/final/LATENCY_AND_LICENSING.md) and [dependency/security review](../reports/final/SECURITY_AND_DEPENDENCIES.md) record current primary-source checks, patchedAPIdependencies and exact limitations. Use the new handoff paired evaluator for JSON/CSV/Markdown; the legacy JSON-list evaluator remains compatible.
## Latency rescue update — 2026-11-28

A dedicated historical ABI adapter now supports explicit `rnnoise_legacy`, with pinned native/source identity, offline provisioning, state isolation, reset/flush and readiness. `auto` remains modern RNNoise. Legacy is a development option with unresolved weight rights and weaker noisy SNR; it has no commercial or official adoption approval.

DPDF/Call spectral adapters stay in `evaluation/neural_candidates.py`, outside the supplier waveform ABI and API enum. The supplier manifest/state/delay/license contract is unchanged; the actual fine-tuned model remains pending. See the [build guide](LEGACY_RNNOISE_BUILD.md), [comparison](../reports/NEURAL_CANDIDATE_COMPARISON.md) and [timing report](../reports/LATENCY_RESCUE_REPORT.md).
