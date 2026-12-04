## Current update — December 4, 2026

Genuine unchanged-ft_v1 CPU streaming is now implemented as `deepfilter_ft_v1_streaming` in the isolated runtime. All 145 tests passed. Full stream throughput is 2.603×; dedicated controlled/paced maxima are 47.360/52.945 ms, with a separate 62.772 ms benchmark outlier. Under 30 ms and 5× full-stream targets remain unmet. RNNoise remains the default. Eight bounded FLEURS clips and local CPU ASR were obtained with approval; preliminary diagnostics do not establish representative acceptance. No final QI clip was accessed. Model/ASR binaries and downloaded recordings are excluded from Git/delivery. See the [current integration guide](../../docs/STATEFUL_STREAMING_GUIDE.md) and its linked dated reports. Earlier phase claims below are historical, including older no-supplier/no-ASR statements and latency successes.

<!-- CURRENT_STATEFUL_UPDATE_END -->

# Frontend integration for Hassani

The backend has been verified over actual localhost HTTP with real RNNoise and DeepFilterNet inference. See [verified/http-verification.json](verified/http-verification.json). Files in `verified/` are captured responses using public English digit development audio. IDs are historical examples and expire; request new ones when integrating. [mocks.json](mocks.json) is deliberately separate and does not establish actual failure timing.

Start one worker from the project root:

```powershell
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:RAYON_NUM_THREADS='1'
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Default frontend origins: `http://localhost:5173` and `http://127.0.0.1:5173`. Override `QUANTUM_CORS_ORIGINS` with comma-separated explicit origins before startup; `*` is rejected. Use `http://127.0.0.1:8000` as the development base URL. CORS is not authentication. Public deployment/authentication is outside this prototype handoff. Audio stays in process memory; use local data and obtain permission before connecting any private deployment.

| Method/path | Request | Response / UI behavior |
|---|---|---|
| GET `/api/health` | None | Service availability, neural/default readiness, busy status, cache age; service `ok` alone does not prove a neural model is ready |
| GET `/api/models` | None | Real inventory/readiness, default and provisional selection status |
| POST `/api/audio/inspect` | Multipart field `file` | Validated format, warnings, original waveform/spectrogram/stats |
| POST `/api/audio/enhance` | Multipart `file`; query `model`, `wet` | ID, relative `audio_url`, `metrics_url`, enhancement metadata, contract version |
| GET `/api/audio/result/{id}` | Current ID | `audio/wav`, mono 8000 Hz PCM16, `Cache-Control: no-store` |
| GET `/api/audio/metrics/{id}` | Current ID | Processing/model/fallback metadata, original/enhanced comparison data |
| POST `/api/audio/benchmark` | Multipart `file`; query `model=rnnoise` | Short one-core measurement including causal scheduling replay; rejects >5 s |
| GET `/openapi.json`, `/docs` | None | Current schema and Swagger |

Enhance models: `auto`, `rnnoise`, `rnnoise_legacy`, `deepfilter`, `passthrough`, `dsp`. The last two are non-neural diagnostics. `auto` prefers RNNoise and can fall back; read `metadata.fallback`, `status`, warnings and `metadata.model.neural` before labeling output. DeepFilterNet is file-only; do not display its subprocess service duration as live latency. Wet range is 0..1, default 0.8. Lower wet keeps more original audio/noise; do not silently tune on official data.

Accepted upload: uncompressed integer PCM WAV, **mono 8 kHz 16-bit**, nonempty, <=60 s and <=8,000,000 audio bytes. API does not silently convert unsupported formats. Whole request cap is 8,065,536 bytes; at most two admitted POST uploads and eight HTTP requests, one processing job. Upload deadline is 15 s; processing deadline defaults to 20 s. Native cancellation is cooperative. Result cache is <=8 entries, TTL 600 s, <=12 MB combined audio and serialized metadata; eviction/restart may remove an ID earlier. Download promptly and handle 404.

| Status | Meaning | Evidence |
|---|---|---|
| 200 | Successful request, possibly explicitly flagged fallback | Real verified responses; fallback example is a mock |
| 400 | Invalid content length | ASGI contract tests; Uvicorn may reject malformed HTTP first |
| 408 | Upload deadline | Deterministic contract tests and mock |
| 413 | Size limit | Real HTTP capture |
| 422 | WAV/config/model validation | Real HTTP captures |
| 429 | Upload/request/job busy | Real concurrent HTTP capture and contract tests |
| 499 | Disconnected caller; cancellation requested | Contract test; disconnected browser normally cannot receive this response |
| 503 | Neural initialization unavailable | Contract test and mock |
| 504 | Processing deadline | Contract test and mock; slot stays occupied until work actually stops |

Waveform `min`/`max` arrays contain up to 400 equal-duration extrema bins of normalized amplitude, not full waveform samples. X axis is bin index / bin count Ã— duration. Spectrogram arrays have <=64 frequency rows Ã— <=120 time columns, frequencies in Hz, times in seconds, power in dB using a 1 e-12 floor (-120 dB). They are a sampled display, not a calibrated loudness or speech-quality score. Preserve orientation `[frequency][time]`. Audio duration and clipping are in `stats`.

Performance labels: `processing_seconds` and `throughput_x` are finite file processing including initialization; `inference_seconds` is adapter service timing with adapter conversions, not pure neural-kernel time. Streaming causal latency is source-sample capture to output return, with model delay, accumulation and filtering retained; controlled replay and actual paced runs are distinct. A percentile or observed maximum is not a hard guarantee. Display benchmark `latency_target` and verification scope; the modern baseline exceeds 30 ms; the explicit legacy profile result and restrictions are below.

Use [client.js](client.js) for fetch calls and abort handling. Run `python scripts/verify_http_handoff.py --base-url http://127.0.0.1:8000` for actual integration checks, or omit `--base-url` to start/stop a temporary local server. It writes new responses under this directory; preserve delivered evidence first. Sample audio is referenced, not duplicated: [noisy](../../samples/development_noisy.wav), [RNNoise](../../samples/phase2_rnnoise.wav), [DeepFilterNet](../../samples/phase2_deepfilter.wav). Attribution/share-alike details are in [sample manifest](../../samples/manifest.json).
## Latency rescue update â€” 2026-11-28

The model enum adds `rnnoise_legacy` for enhance and benchmark. Default `auto` still selects modern `rnnoise`. Read `/api/models` readiness, `development_only` and `commercial_approval`; label legacy as **development-only low-latency comparison, weight commercial rights pending**, with weaker noisy SNR. Do not silently switch the UI default.

Use the existing multipart `file` field and query `model=rnnoise_legacy&wet=0.8`; endpoint paths and contract 1.1 are unchanged. Actual captures in [latency_rescue/](latency_rescue/) include health/models/enhance/metrics/benchmark and Call V4 rejection. WAV output matched CLI bytes exactly. IDs are historical examples and expire; request new ones. Current OpenAPI includes the enum, and previous `verified/` captures remain historical evidence. Call V4/DPDF are not public choices.

The modern default exceeds 30 ms. Explicit legacy with 10 ms callers measured 23.268 ms controlled and 26.262 ms paced maximum latency; this is not an HTTP/device/network guarantee. Results at 2.5 and 20 ms do not universally pass. Rollback selects `rnnoise` or `auto`. See the [report](../../reports/LATENCY_RESCUE_REPORT.md), [preview attribution](../../samples/latency_rescue_manifest.json) and [build guide](../../docs/LEGACY_RNNOISE_BUILD.md).
