# Quantum Speech Enhancement

Current latency rescue (2026-11-28): the explicit legacy profile with 10 ms callers achieved the observed under 30 ms target; modern RNNoise remains the default. All 120 tests passed. See the [current report](reports/LATENCY_RESCUE_REPORT.md) for quality, licensing and validation limits. Earlier phase measurements below are historical.

Real-Time AI-Based Speech Enhancement System for Telephone Voice Applications · Quantum Intelligence Company Limited · Tanzania IndabaX 2026.

Telephone noise, low-volume callers and network artifacts can damage downstream recognition. This offline CPU prototype cleans 8 kHz mono PCM16 audio before the existing ASR, without generating replacement speech. Swahili/English/code-switch preservation and official recognition improvement remain objectives requiring independent data.

## Final Phase 3 delivery

**106 tests passed,0 failed/errors/skipped.** Actual RNNoise streaming andDeepFilterNet3 file inference remain verified. Final one-core file**7.562 x**, stream**7.650 x**; controlled 10 ms maximum**35.673 ms**, paced 10 ms maximum**46.097 ms**. **Strict 30 ms is not achieved; finite 5 x throughput is achieved.** Defaults/FIR/model architecture unchanged; no speed gain is inferred solely from run-to-run variation.

New: consented recording importer, frozen paired evaluator with aggregate JSON/CSV/Markdown, supplier acceptance gate, explicitCLIwetmix, patched compatibleAPIdependencies and verified team handoffs. Start at [final implementation report](FINAL_IMPLEMENTATION_REPORT.md), [master handoff](handoff/README.md), [acceptance](reports/FINAL_ACCEPTANCE_REPORT.md), [benchmark](reports/FINAL_BENCHMARK_REPORT.md) and [presentation guide](docs/DEVELOPER_PRESENTATION_GUIDE.md).

Representative multilingual/soft-speech WER, official startup evaluation, actual supplier ONNX/ASR, Linux execution and RNNoiseweight rights remain external gates. API contract 1.1/service 0.2.0 is preserved. See exact owner/actions in the acceptance report.

## Historical Phase 2 result

**91 tests passed; no failures/errors/skips.** Both RNNoise streaming and DeepFilterNet3 file inference still run. The paired one-core run measured file throughput **6.90x → 7.46x** and sustained streaming **6.71x → 7.82x**. Resampling alone measured about 2x faster with unchanged FIR design/length and float32 rounding. Results vary by environment; earlier intermediate-run results are retained.

**The <30 ms target is not achieved:** controlled live capture-to-output maxima remain about 34 ms for 2.5–10 ms chunks, and the paced 10 ms run observed 35.52 ms. See [Phase 2 report](PHASE_2_OPTIMIZATION_REPORT.md), [paired results](reports/phase2/BENCHMARK_COMPARISON.md), [causal method](docs/LATENCY_METHODOLOGY.md). Original Phase 1 evidence is preserved under `reports/` and in the original five commits.

## Scope and team

Gloria Beneth Mbilinyi: this repository's ingestion, validation, DSP/resampling, neural adapters, CPU streaming, Python/CLI/FastAPI interfaces, testing, benchmarks and documentation. Claverfred Mhidze: training/fine-tuning/export (not performed here). Hassani Mfwangavo: complete frontend (not implemented here). Wilson Mathias Magesa: authorized private evaluation/business acceptance/adoption (pending). Mid-point: 2 December 2026; final presentation: 8 December 2026.

TZS 0 software/API budget. No paid services, training, CUDA, GPU, VM installation, administrator/system changes, private dataset upload or remote Git push. Verified environment is Windows/Python 3.11.9, six physical/twelve logical CPUs and about 16 GB RAM. Python 3.12 is permitted but untested; Python 3.13+ is excluded because G.711 simulation uses `audioop`.

## Architecture and features

Bounded WAV/array/PCM ingestion → strict or conversion validation → fixed gain/persistent gentle high-pass → stateful polyphase FIR → independent neural state/frame buffer → aligned wet/dry mix and output safety → anti-alias downsampling → 8 kHz mono PCM16.

The core is framework-independent. File conversion supports 8/16/48 kHz and documented integer PCM widths/channels. Streaming preserves FIR/model state, partial frames, sample ordering, exact duration and EOS drain. File/upload duration defaults to 60 s; streaming lifetime defaults to caller-managed/unlimited with bounded buffers, recent timing/warning history, and optional `stream_max_seconds`. Fallback is explicit **passthrough, not enhanced audio**, with a conservative gain transition after runtime failure. No echo-reference cancellation, missing-word recovery, SIP/VoIP integration or frontend is included.

## Windows setup and commands

Run in the existing project directory:

```powershell
.\scripts\setup.ps1
.\scripts\test.ps1
.venv\Scripts\python.exe cli.py models
.venv\Scripts\python.exe cli.py enhance --input samples/development_noisy.wav --output outputs/enhanced.wav --model rnnoise
.\scripts\run.ps1
```

Setup reuses Python 3.11 `.venv`, installs pinned packages, provisions only a hash-pinned ~13.3 MB native provider asset when needed, and verifies actual native inference plus `pip check`. The unused pyrnnoise frontend distribution is not required or installed. `.venv`, binaries, caches and private data are excluded from Git/source ZIP. Existing verified native assets are reused; [asset instructions](models/README.md) explain local/offline provisioning and hashes. No FFmpeg is required. Source-editable install uses a process-local build temp directory, not global settings.

Optional DeepFilterNet asset: `.venv\Scripts\python.exe scripts/fetch_deepfilter.py`. Its official CPU executable is file-only here. Linux: `sh scripts/setup.sh` and `sh scripts/run.sh`; [actual Linux execution remains pending](docs/LINUX_DEPLOYMENT.md).

## Python and CLI

```python
from audio_pipeline import AudioPipeline, PipelineConfig, clean_audio
result = clean_audio('input.wav', 'enhanced.wav', model='rnnoise', fail_safe=False)
pipeline = AudioPipeline(PipelineConfig(model='rnnoise', stream_max_seconds=None))
array_result = pipeline.process_array(normalized_mono_array, sample_rate=8000)
pcm_result = pipeline.process_pcm(little_endian_int16_bytes)
with pipeline.create_session() as session:
    cleaned = session.process(pcm_chunk)  # e.g. 160 bytes every 10 ms
    tail = session.flush()               # forward once at end of call
```

Each caller needs a separate session; do not share one concurrently or reset per chunk. Inspect `status`, `fallback`, `warnings`, model identity and timing-method fields. `auto` provisionally selects RNNoise, with no claim of multilingual/production acceptance. Array output is normalized float32; WAV/PCM boundaries are 8 kHz mono signed PCM16.

```powershell
.venv\Scripts\python.exe cli.py --help
.venv\Scripts\python.exe cli.py inspect --input samples/development_noisy.wav
.venv\Scripts\python.exe cli.py validate --input samples/development_noisy.wav
.venv\Scripts\python.exe cli.py batch --input samples --output outputs/batch --model rnnoise
.venv\Scripts\python.exe cli.py simulate --input samples/0_jackson_10.wav --output outputs/noisy.wav --noise traffic --snr 5 --seed 42 --codec alaw --bandlimit
.venv\Scripts\python.exe cli.py evaluate --input samples/phase2_rnnoise.wav --reference samples/development_clean.wav
.venv\Scripts\python.exe cli.py wer --pairs <PRIVATE_PAIRED_HYPOTHESES_JSON>
.venv\Scripts\python.exe cli.py benchmark --input samples/development_noisy.wav --model rnnoise --report work/local_benchmark
.venv\Scripts\python.exe scripts/final_benchmark.py
```

`--convert` on inspect/validate/enhance/batch enables the documented PCM conversion. Noise traffic/crowd/wind approximations are synthetic; G.711 A/μ-law, low level, bandwidth and basic packet-loss simulation are implemented. No full datasets or ASR models are downloaded automatically.

## Integration, data and acceptance

API base `http://127.0.0.1:8000`, Swagger `/docs`, OpenAPI `/openapi.json`, contract **1.1**, service **0.2.0**. Existing endpoints/response keys are preserved with additive readiness/version fields. Health distinguishes service availability from verified local neural readiness. See [Hassani's guide](docs/API_INTEGRATION_GUIDE.md); [Claverfred's contract](docs/MODEL_INTEGRATION_GUIDE.md) now requires a model hash and validates static waveform/state tensors. No actual fine-tuned ONNX model has been supplied/integrated.

Public speech remains three English digits from FSDD v1.0.10, with CC BY-SA 4.0 attribution/derivatives in `samples/manifest.json` and `samples/phase2_manifest.json`. No new authentic multilingual recordings were obtained. [The consented recording kit](data/recording_kit/README.md) contains invented prompts and blank transcript/manifest templates, not fabricated observations. Local consented development folders are ignored; Quantum's official clips remain locked independent evaluation only. [Governance](docs/DATA_GOVERNANCE.md) and [testing guide](docs/TESTING_GUIDE.md) cover private aggregate evaluation.

Tiny-fixture aligned SNR and level checks are in [Phase 2 multilingual/development report](reports/phase2/MULTILINGUAL_EVALUATION_REPORT.md); signal metrics do not establish WER or speech preservation. Official WER, clean-speech safety, key-detail improvement, multilingual preservation and startup adoption remain pending. DeepFilterNet attenuated the synthetic low-volume digit fixture substantially; representative listening/ASR checks are still needed.

**RNNoise model-weight rights remain an adoption/redistribution blocker.** [Licensing review](docs/MODEL_LICENSING_REVIEW.md) distinguishes code, provider packaging and embedded weights; DeepFilterNet has an explicit upstream code/weight license statement but does not solve this adapter's streaming delay. Project source licensing remains an owner decision. [Known limitations](docs/KNOWN_LIMITATIONS.md) and [traceability](docs/REQUIREMENTS_TRACEABILITY.md) identify remaining acceptance work.

The original five commits are ancestors of the Phase 2 history on `feature/audio-pipeline`. No remote is configured and nothing was pushed. Restore the complete delivered bundle with `git clone -b feature/audio-pipeline <PHASE2_BUNDLE> quantum-speech-enhancement-restored`; inspect history before any later team integration. The user must separately confirm the future team remote/branch structure, fetch/review/merge safely, rerun tests and push through their own account. Do not force-push or overwrite team work.
## Latency rescue update — 2026-11-28

The latest [latency rescue report](reports/LATENCY_RESCUE_REPORT.md) adds explicit development option `rnnoise_legacy`. With 10 ms callers it measured 23.268 ms controlled and 26.262 ms paced maximum latency, 14.862× file throughput and 15.366× streaming throughput. Actual neural inference and all 120 tests passed. Modern RNNoise remains the default.

The [comparison](reports/NEURAL_CANDIDATE_COMPARISON.md) includes rejected DPDF/Call models and quality/rights restrictions. The [build/provision guide](docs/LEGACY_RNNOISE_BUILD.md) uses isolated local tools and offline inference after asset preparation. Weight commercial rights, multilingual WER, Linux and official startup acceptance remain pending. Earlier phase counts/results are historical; use the current report for rescue acceptance.
