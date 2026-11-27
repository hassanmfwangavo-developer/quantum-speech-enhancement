# Quantum Speech Enhancement

Real-Time AI-Based Speech Enhancement System for Telephone Voice Applications.
Quantum Intelligence Company Limited · Tanzania IndabaX 2026.

Gloria Beneth Mbilinyi's audio pipeline and Python ML scope. No training, complete frontend, remote publishing, or live telecom integration.

Telephone noise, codec artifacts and low-volume callers can damage downstream recognition. This project provides offline CPU preprocessing before ASR while preserving the received waveform rather than generating replacement speech. Swahili, English and mixed-language preservation are objectives that still require representative independent evaluation.

The prototype runs locally on the accessed Windows environment. Both neural engines executed actual inference; RNNoise supports stateful PCM streaming and DeepFilterNet supports complete files. All 46 automated tests passed. The controlled RNNoise report measured about **5.13x real time on one verified CPU core** and a **34.58 ms conservative added-latency bound including P95 compute**. The below-30-ms target is **not achieved**. Results are environment-specific; consult the JSON/Markdown reports for methods and limitations.

## Scope and team

Gloria Beneth Mbilinyi: ingestion, validation, DSP/resampling, model adapters, CPU inference, stateful streaming, Python/CLI/backend interfaces, tests, benchmarks and documentation (this repository).

Claverfred Mhidze: dataset preparation, training/fine-tuning and model export (not performed here). Hassani Mfwangavo: complete frontend/demo dashboard (not implemented here). Wilson Mathias Magesa: authorized independent evaluation, business acceptance and adoption decision (pending).

Mid-point evaluation: 2 December 2026. Final presentation: 8 December 2026. Software/API budget: TZS 0. No paid inference, cloud hosting, GPU, CUDA, model training or external data upload was used.

## Architecture and features

Validated telephone audio → PCM normalization → fixed gain/gentle persistent high-pass → causal resampling → stateful neural denoiser → delay-aligned wet/dry mix and clipping guard → anti-alias downsampling → 8 kHz mono PCM16 → existing ASR.

* WAV, normalized NumPy arrays, int16 PCM bytes and independent streaming sessions.
* Strict telephone mode, optional PCM conversion, bounded sizes/duration/chunks, silence/clipping warnings.
* Stateful 8/16/48 kHz FIR resampling; correct partial frames, EOS draining, reset/close and session isolation.
* Actual RNNoise native CPU inference; optional official DeepFilterNet3 Rust executable; explicit passthrough fallback and optional non-neural DSP mode.
* Future supplier waveform ONNX/recurrent-state contract (mock-tested; real model pending).
* Reproducible synthetic noise/SNR, telephone bandwidth, G.711 A/μ-law and basic zero-packet loss simulation.
* CLI, local FastAPI/OpenAPI integration, bounded waveform/spectrogram payloads and public before/after development audio.
* One-core benchmark JSON/CSV/Markdown, aligned SNR/SI-SDR, transcript WER, key-detail scoring and optional local-only proxy ASR interface.

## Requirements and installation

Verified environment: Python 3.11.9, Windows build 26200, AMD64 CPU, six physical/twelve logical cores, about 16 GB RAM. Inference is CPU only. No FFmpeg, system Python changes or administrator privileges are required. The existing `.venv` was reused. Python 3.12 is permitted by packaging but untested; 3.13+ is excluded because G.711 simulation uses standard-library `audioop`.

On Windows, open PowerShell in the project folder and run:

```powershell
.\scripts\setup.ps1
.\scripts\test.ps1
.venv\Scripts\python.exe cli.py models
.venv\Scripts\python.exe cli.py enhance --input samples/development_noisy.wav --output outputs/enhanced.wav --model rnnoise
.\scripts\run.ps1
```

The setup script detects/reuses Python 3.11, installs the verified small dependency set and the RNNoise wheel's native library, and installs this project as an editable package. It uses a project-local build temporary directory to work around older setuptools interpreting braces in the desktop sandbox's default temp path; this changes no system environment settings. If local script execution is restricted, use your organization's approved script-running process; do not change a global security policy.

DeepFilterNet is optional and requires an explicit small asset download:

```powershell
.venv\Scripts\python.exe scripts/fetch_deepfilter.py
.venv\Scripts\python.exe cli.py enhance --input samples/development_noisy.wav --output outputs/deepfilter.wav --model deepfilter
```

Linux: `sh scripts/setup.sh`, `sh scripts/run.sh`; then follow [Linux deployment](docs/LINUX_DEPLOYMENT.md). Those server steps have not been executed here. For offline deployment, provision matching platform wheels and approved assets once, then install with `--no-index`. Inference has no online dependency. See [local assets](models/README.md) for sizes/checksums and [candidate verification](docs/MODEL_CANDIDATES.md).

The core package requires NumPy/SciPy; web, testing, neural and optional ASR/ONNX dependencies are separated in packaging/docs. `requirements-verified.txt` captures the tested environment; the RNNoise binary-provider wheel is installed separately with `--no-deps` because its high-level plotting/audiolab dependencies are unused. Do not use that package's frontend CLI. Actual dependency versions/notices are under `reports/dependencies.json` and `docs/licenses/`.

## Python interfaces

```python
from audio_pipeline import AudioPipeline, PipelineConfig, clean_audio

result = clean_audio('input.wav', 'enhanced.wav', model='rnnoise', fail_safe=False)
print(result.metadata)

pipeline = AudioPipeline(PipelineConfig(model='rnnoise', wet=0.8))
array_result = pipeline.process_array(normalized_mono_array, sample_rate=8000)
pcm_result = pipeline.process_pcm(little_endian_int16_bytes)

with pipeline.create_session() as session:
    # One fresh session per caller. Feed 160 bytes every 10 ms for latency testing.
    output_pcm = session.process(pcm_chunk)
    remaining_pcm = session.flush()  # forward this tail once, then the session is closed
```

Outputs remain 8 kHz mono PCM16 at file/byte boundaries; array results are normalized float32. Input/output sample counts are preserved after fixed-delay compensation. `status`, `fallback`, `warnings` and delay measurement status must be inspected. With `fail_safe=True`, an unavailable/failed model explicitly activates delayed passthrough; it does not count as working neural inference. `auto` selects RNNoise provisionally, not a tuned winner. DeepFilterNet's file adapter does not support `create_session()`.

## CLI and backend

```powershell
.venv\Scripts\python.exe cli.py --help
.venv\Scripts\python.exe cli.py inspect --input samples/development_noisy.wav
.venv\Scripts\python.exe cli.py validate --input samples/development_noisy.wav
.venv\Scripts\python.exe cli.py batch --input samples --output outputs/batch --model rnnoise
.venv\Scripts\python.exe cli.py simulate --input samples/0_jackson_10.wav --output outputs/noisy.wav --noise traffic --snr 5 --seed 42 --codec alaw --bandlimit
.venv\Scripts\python.exe cli.py evaluate --input samples/development_rnnoise.wav --reference samples/development_clean.wav
.venv\Scripts\python.exe cli.py wer --pairs <PRIVATE_PAIRED_HYPOTHESES_JSON>
.\scripts\benchmark.ps1
```

`--convert` on inspect/validate/enhance/batch permits documented 8/16/48 kHz stereo/bit-depth conversion. Default strict WAV mode requires 8 kHz mono PCM16. Unsupported formats have meaningful errors. No real environmental noise or speech is synthesized by the noise commands.

Service base URL: `http://127.0.0.1:8000`, Swagger `/docs`, OpenAPI `/openapi.json`. Upload multipart `file` to `/api/audio/enhance?model=rnnoise`; the JSON response provides audio and metrics URLs. Detailed contracts, preview units, mock fixtures, error codes, CORS and expiration are in [Hassani's integration guide](docs/API_INTEGRATION_GUIDE.md). This local prototype has no complete frontend or public deployment.

## Verification and measured results

Run `python scripts/verify_demo.py` to rebuild small public development pairs and reports; `python scripts/smoke_interfaces.py` checks all CLI commands and an actual temporary localhost server. Automated tests: `python -m pytest`; real neural tests require both local assets. [Testing guide](docs/TESTING_GUIDE.md) distinguishes mocks, neural inference, performance, private evaluation and proxy ASR.

The three FSDD English digit clips plus synthetic noise total 2.690625 seconds in the demonstration mixture. Aligned SNR: noisy 5.00 dB, RNNoise 8.43 dB, DeepFilterNet3 9.28 dB. These are development waveform comparisons, not recognition/intelligibility claims. Native RNNoise correlation lag: 960 samples at 48 kHz. See [benchmark](reports/BENCHMARK_REPORT.md), [audio quality](reports/AUDIO_QUALITY_REPORT.md), [test report](reports/TEST_REPORT.md), [implementation report](reports/IMPLEMENTATION_REPORT.md) and [static audio/waveform/spectrogram preview](reports/COMPARISON_PREVIEW.html).

WER reduction ≥20%, clean WER loss ≤1 percentage point, key-detail improvement ≥15 percentage points, representative Swahili/mixed-language preservation and startup adoption are **pending**. No startup dataset, production ASR or private recording was accessed. Linux execution and actual supplier ONNX inference are pending. See [known limitations](docs/KNOWN_LIMITATIONS.md) and [traceability](docs/REQUIREMENTS_TRACEABILITY.md).

## Data, integration and licenses

Bundled public speech: Free Spoken Digit Dataset v1.0.10, Jackson recordings, CC BY-SA 4.0; attribution, sources, split, hashes and derivative transformations are in `samples/manifest.json`. Synthetic signals are labeled. [Data governance](docs/DATA_GOVERNANCE.md) keeps training/development separate from locked independent evaluation; real customer calls stay on Quantum's private servers.

Claverfred: deliver model artifacts and state/delay metadata according to [model integration](docs/MODEL_INTEGRATION_GUIDE.md). Wilson: run the aggregate-only private evaluator using [testing instructions](docs/TESTING_GUIDE.md), then decide acceptance. Hassani: use the API guide and marked mock response. No training or teammate frontend work was performed.

Third-party [licenses and notices](docs/THIRD_PARTY_LICENSES.md) are recorded separately. RNNoise's current model-weight license clarification remains a commercial redistribution review item; DeepFilterNet upstream explicitly licenses code and weights. Neural assets/virtual environment are not included in the source archive. Project source licensing remains an owner decision.

## Git history and delivery

Development branch: `feature/audio-pipeline`. All local commits use the confirmed author Gloria Beneth Mbilinyi <gloriambilinyi5@gmail.com>. No remote was configured and nothing was pushed or uploaded. The source ZIP excludes `.venv`, private data, credentials and model caches. The verified bundle preserves local commits.

```powershell
git clone -b feature/audio-pipeline quantum-speech-enhancement.bundle quantum-speech-enhancement-restored
Set-Location quantum-speech-enhancement-restored
git log --oneline
git status
```

For future team GitHub integration, **you** first confirm the team repository URL and branch structure. Only then run `git remote add origin <TEAM_REPOSITORY_URL>`, `git fetch origin`, inspect `git branch -a`, `git log --oneline --graph --all` and `git status`, and review how the existing team branch relates to this history. Use a normal merge/review to preserve both histories; unrelated histories need an explicit integration decision before any merge. After resolving conflicts and rerunning checks, you may run `git push -u origin feature/audio-pipeline` and open a PR. Do not force-push or overwrite team work. These remote commands were not executed here.
