## Final focused CPU pass — December 4, 2026

Retained only a float32 grouped-convolution matrix kernel. The predeclared 10.7625-second full-stream confirmation improved 2.249× → 2.361× (4.99% geometric paired gain), with all three pairs improving. Short-fixture results were mixed and are preserved; this is not an unconditional gain. **5× remains unmet.** New short-fixture maxima are 49.676 ms controlled and 84.855 ms paced; supplier algorithmic latency remains 40 ms and under 30 ms fails. Original weights, lookahead, all 25 starting commits and all 145 existing tests are preserved. Final suite: **155 passed**.

Preallocated ring/input/state and copy-elision trials were rejected after a negative isolated ablation. Native waveform error remains below 8e-9; 60-second output was byte-identical to baseline with fixed state and flat sampled RSS. Real localhost API/CLI and offline public-digit streaming ASR checks passed. The Run B and frozen sim_v1/dev workflows are prepared, but actual Run B/data/production-ASR/representative acceptance remain pending. Five official QI clips were not accessed. Full measurements and every repeat are in the latest CPU performance report; earlier results below are historical.

[Full CPU report](reports/CPU_PERFORMANCE_OPTIMIZATION_REPORT.md).

<!-- CPU_PERFORMANCE_PASS_END -->

## Current update — December 4, 2026

Genuine unchanged-ft_v1 CPU streaming is now implemented as `deepfilter_ft_v1_streaming` in the isolated runtime. All 145 tests passed. Full stream throughput is 2.603×; dedicated controlled/paced maxima are 47.360/52.945 ms, with a separate 62.772 ms benchmark outlier. Under 30 ms and 5× full-stream targets remain unmet. RNNoise remains the default. Eight bounded FLEURS clips and local CPU ASR were obtained with approval; preliminary diagnostics do not establish representative acceptance. No final QI clip was accessed. Model/ASR binaries and downloaded recordings are excluded from Git/delivery. See the [current integration guide](docs/STATEFUL_STREAMING_GUIDE.md) and its linked dated reports. Earlier phase claims below are historical, including older no-supplier/no-ASR statements and latency successes.

<!-- CURRENT_STATEFUL_UPDATE_END -->

# Quantum Speech Enhancement

**Real-Time AI-Based Speech Enhancement for Telephone Voice Applications**

Quantum Intelligence Company Limited · Tanzania IndabaX 2026

An offline, CPU-only audio processing prototype that reduces background noise before automatic speech recognition (ASR). It accepts 8 kHz mono PCM16 telephone audio, preserves streaming state and returns enhanced audio in the same format. It does not generate replacement speech.

> **Development status:** Audio pipeline implemented and locally verified. The explicit `rnnoise_legacy` development profile achieved the observed sub-30 ms latency target with 10 ms caller chunks. Modern RNNoise remains the default. Official multilingual/ASR evaluation, commercial model-weight rights and Linux execution remain pending.

## Current results

| Metric | Target | Latest verified development result |
|---|---|---|
| Controlled causal latency | < 30 ms | 23.268 ms |
| Paced causal latency | < 30 ms | 26.262 ms |
| Single-core file throughput | ≥ 5× real time | 14.862× |
| Single-core streaming throughput | ≥ 5× real time | 15.366× |
| Automated tests | All applicable tests pass | 120 passed; 0 failed, errors or skipped |
| Audio output | 8 kHz mono PCM16 | Verified |
| Software/API budget | TZS 0 | TZS 0 |

The timing results apply to `rnnoise_legacy` with 10 ms callers (80 samples / 160 bytes), one logical CPU, Windows AMD64 and Python 3.11.9. They are observed maxima across three short repeats per timing mode, not hard production guarantees. The benchmark used a 2.690625-second public English-digit fixture with synthetic noise. See the [latency rescue report](reports/LATENCY_RESCUE_REPORT.md) for all repeats, settings and limitations.

## Architecture

```mermaid
flowchart TD
    A[Telephone audio: 8 kHz mono PCM16] --> B[Ingestion and validation]
    B --> C[Normalization, high-pass filter and gain]
    C --> D[Stateful polyphase FIR upsampling]
    D --> E[Stateful neural denoiser]
    E --> F[Aligned wet/dry mixing and output safety]
    F --> G[Anti-alias downsampling]
    G --> H[Enhanced 8 kHz mono PCM16]
    H -.-> I[Startup ASR: external integration]
```

The RNNoise adapters operate at 48 kHz with 480-sample frames. Each caller has an independent session that retains filter history, partial frames and neural state. The pipeline supports exact duration preservation, explicit fallback metadata, bounded resources and end-of-stream flushing. The core is accessible through Python, CLI and FastAPI.

## Neural models and selection

| Model | Streaming | Controlled / paced max (10 ms) | File / stream throughput | Noisy SNR | Decision |
|---|---|---|---|---|---|
| Modern RNNoise | Yes | 34.475 / 35.735 ms | 5.750× / 5.872× | 8.426 dB | Default baseline |
| Legacy RNNoise | Yes | 23.268 / 26.262 ms | 14.862× / 15.366× | 6.765 dB | Explicit low-latency development profile |
| DeepFilterNet3 | No (file only) | Not verified | See historical benchmarks | 9.279 dB | File-quality baseline |
| DPDFNet 8 kHz | Experimental | 174.574 / 69.805 ms | 2.317× / 2.871× | 11.402 dB | Rejected: timing and throughput |
| Call Denoiser V4 | Experimental | 25.381 / 20.890 ms | 6.791× / 7.205× | 7.218 dB | Rejected: quiet-speech attenuation |

The input fixture SNR was 5.000 dB. Legacy RNNoise improves SNR while preserving clean speech levels on this fixture, but modern RNNoise achieves stronger noisy-speech SNR. These signal measurements do not establish word preservation or WER improvement. DPDFNet and Call V4 are isolated research comparisons, not API model choices. See the [candidate comparison](reports/NEURAL_CANDIDATE_COMPARISON.md).

## Technology stack

- Python 3.11, NumPy and SciPy: audio processing and DSP.
- RNNoise and DeepFilterNet3: pretrained neural speech enhancement.
- ctypes and native C libraries: CPU inference; portable Zig/Clang/LLD for the reproducible legacy build.
- ONNX Runtime CPU: isolated candidate experiments and optional supplier-model interface.
- FastAPI and Uvicorn: local REST service; Pytest: regression testing; Git and SHA256: versioning and asset integrity.

## Project structure

```text
audio_pipeline/      Core ingestion, DSP, streaming and neural adapters
api/                 FastAPI service and resource controls
evaluation/          Signal metrics, latency, WER and evaluation tools
scripts/             Setup, provisioning, testing and benchmark utilities
tests/               Main regression suite
tests_rescue/        Additional neural candidate and legacy tests
samples/             Attributed public development audio
data/recording_kit/  Consent guide and transcript templates
models/              Asset provisioning instructions and example manifest
handoff/             Frontend, model, deployment, demo and evaluation guides
docs/                Architecture, licensing and integration documentation
reports/             Historical and latest verification evidence
cli.py               Command-line interface
```

## Windows setup

From the repository root, using Python 3.11 and PowerShell:

```powershell
.\scripts\setup.ps1
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe cli.py models
.\scripts\test.ps1
```

Setup reuses the local `.venv` and provisions the pinned modern RNNoise asset when needed. No FFmpeg is required. The legacy model must be built/provisioned explicitly using [the verified legacy guide](docs/LEGACY_RNNOISE_BUILD.md). Do not use arbitrary DLLs. Optional DeepFilterNet file inference can be provisioned with:

```powershell
.venv\Scripts\python.exe scripts/fetch_deepfilter.py
```

Native/model binaries, compiler, virtual environments and private audio are excluded from Git. See [asset instructions](models/README.md) and [licensing](docs/MODEL_LICENSING_REVIEW.md) before obtaining or sharing assets. Python 3.12 is permitted but untested; Python 3.13+ is excluded. Linux setup scripts exist, but actual Linux execution, including a compatible legacy build, remains pending.

## Quick demonstration

```powershell
.venv\Scripts\python.exe cli.py inspect --input samples/development_noisy.wav
.venv\Scripts\python.exe cli.py models
.venv\Scripts\python.exe cli.py enhance --input samples/development_noisy.wav --output outputs/modern_enhanced.wav --model rnnoise
.venv\Scripts\python.exe cli.py enhance --input samples/development_noisy.wav --output work/legacy-preview.wav --model rnnoise_legacy --wet 0.8
Invoke-Item .\samples\development_noisy.wav
Invoke-Item .\work\legacy-preview.wav
```

The legacy command requires the verified native artifact. Check model readiness, neural status and `fallback` before interpreting outputs. Fallback is unenhanced passthrough, not a successful neural result.

## Python integration

```python
from audio_pipeline import AudioPipeline, PipelineConfig, clean_audio

result = clean_audio('input.wav', 'enhanced.wav', model='rnnoise', fail_safe=False)

# Explicit low-latency development profile (requires provisioned legacy asset).
pipeline = AudioPipeline(PipelineConfig(model='rnnoise_legacy', stream_max_seconds=None))
with pipeline.create_session() as session:
    # pcm_chunks is supplied by the caller: 160 PCM16 bytes per 10 ms chunk.
    for pcm_chunk in pcm_chunks:
        cleaned = session.process(pcm_chunk)
        # Forward cleaned output to the downstream consumer when available.
    tail = session.flush()  # Forward once at the end of the call.
```

Each caller needs its own session. Do not reset the model for every chunk or share a session concurrently. The pipeline also provides `process_array` and `process_pcm` interfaces. See [architecture](docs/ARCHITECTURE.md) and [model integration](docs/MODEL_INTEGRATION_GUIDE.md).

## REST API

Start the local backend:

```powershell
.\scripts\run.ps1
```

Base URL: `http://127.0.0.1:8000` · Swagger: `http://127.0.0.1:8000/docs` · OpenAPI: `/openapi.json` · Service 0.2.0 / contract 1.1.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Service health and readiness |
| GET | `/api/models` | Model inventory and availability |
| POST | `/api/audio/inspect` | Audio metadata and preview |
| POST | `/api/audio/enhance` | Upload and enhance audio |
| POST | `/api/audio/benchmark` | Bounded benchmark |
| GET | `/api/audio/result/{key}` | Retrieve enhanced WAV |
| GET | `/api/audio/metrics/{key}` | Retrieve metrics and visualization data |

Example (PowerShell, using curl.exe):

```powershell
curl.exe -F "file=@samples/development_noisy.wav" "http://127.0.0.1:8000/api/audio/enhance?model=rnnoise_legacy&wet=0.8"
```

Use the returned `audio_url` and `metrics_url` to retrieve results. The HTTP API is a local file-based integration interface, not a live telephony transport. HTTP upload duration is not causal streaming latency. See [frontend handoff](handoff/frontend/README.md) and [API guide](docs/API_INTEGRATION_GUIDE.md).

## Testing and reproducibility

The final combined suite reported 120 passing tests. The main environment intentionally excludes the optional ONNX comparison runtime; the full rescue suite requires the locally prepared isolated environment and provisioned assets:

```powershell
.\work\latency-rescue\venv\Scripts\python.exe -m pytest tests tests_rescue -q
```

For existing main-environment checks, use `scripts/test.ps1`. For benchmark reproduction, see `scripts/benchmark_latency_rescue.py`, the [latency methodology](docs/LATENCY_METHODOLOGY.md) and [raw evidence](reports/latency_rescue/). Actual neural inference, state isolation, reset/flush, output alignment, fallback and HTTP integration were tested. Earlier Phase 1–3 results are historical and remain preserved in `reports/`.

## Team integration

| Team member | Responsibility | Handoff |
|---|---|---|
| Gloria Beneth Mbilinyi | Audio pipeline, Python ML backend, testing and benchmarks | [Demo](handoff/demo/README.md) |
| Hassani Mfwangavo | Frontend dashboard and browser integration | [Frontend](handoff/frontend/README.md) |
| Claverfred Mhidze | Model training, fine-tuning and export | [Model](handoff/model/README.md) |
| Wilson Mathias Magesa / Quantum Intelligence | Authorized private evaluation and adoption | [Evaluation](handoff/evaluation/README.md) |

[Master handoff](handoff/README.md) · [Linux deployment](handoff/deployment/README.md)

Midpoint: 2 December 2026. Final presentation: 8 December 2026.

This component is published on the shared repository's `feature/audio-pipeline` branch. The original development history has been preserved and the shared repository initial history merged without rewriting commits. Team integration into `develop` and `main` requires coordination; do not force-push.

## Acceptance and limitations

| Requirement | Status |
|---|---|
| < 30 ms latency | Achieved locally for explicit legacy profile with 10 ms callers; not universal |
| ≥ 5× one-core throughput | Achieved locally |
| ≥ 20% relative noisy WER reduction | Pending official ASR evaluation |
| ≤ 1 percentage point clean WER degradation | Pending |
| ≥ 15 percentage point key-detail improvement | Pending |
| Representative Swahili/English/code-switch testing | Pending |
| Actual supplier model and production ASR integration | Pending |
| Linux execution and frontend completion | Pending |
| Commercial model-weight clearance and startup adoption | Pending |

The current implementation does not include reference-based echo cancellation, lost-word recovery, SIP/VoIP integration or the complete frontend. Production latency and concurrency are not guaranteed by finite local tests.

## Data governance and licensing

Quantum's official evaluation clips are separate from development and must not be used for training, fine-tuning or optimization. Use consented recordings and reviewed transcripts for development; see the [recording kit](data/recording_kit/README.md) and [data governance](docs/DATA_GOVERNANCE.md). Public FSDD audio derivatives retain CC BY-SA 4.0 attribution and share-alike conditions.

Modern and legacy RNNoise code is BSD-3-Clause, but exact embedded-weight commercial/redistribution rights remain unresolved. Legacy is development-only. DeepFilterNet upstream explicitly licenses code and weights under MIT/Apache-2.0. See the [licensing review](docs/MODEL_LICENSING_REVIEW.md) and [third-party notices](docs/THIRD_PARTY_LICENSES.md). Project source licensing is a project-owner decision. Do not commit private recordings, credentials or uncertain model binaries.

## Key documentation

- [Latest latency rescue report](reports/LATENCY_RESCUE_REPORT.md)
- [Neural candidate comparison](reports/NEURAL_CANDIDATE_COMPARISON.md)
- [Legacy build and provisioning](docs/LEGACY_RNNOISE_BUILD.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Latency methodology](docs/LATENCY_METHODOLOGY.md)
- [Testing guide](docs/TESTING_GUIDE.md)
- [Historical Phase 3 implementation report](FINAL_IMPLEMENTATION_REPORT.md)
- [Historical Phase 3 acceptance report](reports/FINAL_ACCEPTANCE_REPORT.md)
- [Historical Phase 3 benchmark report](reports/FINAL_BENCHMARK_REPORT.md)

Use the latest latency rescue report for current performance and acceptance claims. Historical reports are retained for traceability, not as current results.
