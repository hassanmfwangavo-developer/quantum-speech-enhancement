# Backend contract for Hassani

Start `scripts/run.ps1` or `sh scripts/run.sh`. Base URL is `http://127.0.0.1:8000`; Swagger is `/docs`; machine-readable schema is `/openapi.json` (also saved under `reports/openapi.json`). No complete frontend is included.

| Method | Path | Contract |
|---|---|---|
| GET | `/api/health` | Service status; does not guarantee model availability |
| GET | `/api/models` | Local engine availability, neural flag, streaming support and model metadata |
| POST | `/api/audio/inspect` | Multipart `file`, strict telephone WAV; returns metadata, warnings and bounded preview |
| POST | `/api/audio/enhance?model=auto&wet=0.8` | Multipart `file`; returns result ID, relative audio/metrics URLs, measured processing metadata |
| POST | `/api/audio/benchmark?model=rnnoise` | Multipart `file` up to 5 seconds; one controlled repeat, JSON timings |
| GET | `/api/audio/result/{id}` | Enhanced 8 kHz mono PCM16 WAV download |
| GET | `/api/audio/metrics/{id}` | Processing metadata plus original/enhanced waveform envelopes and spectrograms |

Upload example in browser JavaScript:

```javascript
const body = new FormData();
body.append('file', selectedFile);
const response = await fetch('http://127.0.0.1:8000/api/audio/enhance?model=rnnoise', { method: 'POST', body });
if (!response.ok) throw new Error((await response.json()).detail);
const result = await response.json();
audioElement.src = 'http://127.0.0.1:8000' + result.audio_url;
const metrics = await fetch('http://127.0.0.1:8000' + result.metrics_url).then(r => r.json());
```

Do not manually set multipart Content-Type; the browser supplies its boundary. Uploaded names are ignored. Default file limit is 8,000,000 bytes, maximum duration 60 s, strict 8 kHz/mono/16-bit PCM WAV only. Oversize file/body returns 413, malformed or unsupported audio/settings 422, unknown/expired result 404, unavailable required runtime 503. `status='fallback'`, `fallback=true`, and warnings must remain visible in the frontend when fail-safe mode activates.

Metadata includes model/version, input/output rates/counts, duration, channels, bit depth, processing seconds, real-time factor, throughput, inference seconds, algorithmic/resampling/frame delay information and measurement status. DeepFilterNet is file-only and its total streaming latency is unavailable. Request duration must not be displayed as audio algorithmic latency.

Waveform previews contain up to 400 min/max bins across the full duration; these are envelopes, not playable raw PCM. Spectrograms include frequencies in Hz, times in seconds and a frequency-by-time power dB matrix capped at 64x120. Small signals have fewer bins. They do not establish intelligibility or WER.

Example fixture is `reports/api_response.example.json`; dynamic IDs and timings are explicitly mocked there. Development before/after WAV and actual comparison payload are in `samples/`. Public recordings and derivatives require CC BY-SA attribution; see the dataset manifest.

Results live in memory: at most eight entries/12 MB of audio plus bounded preview metadata, TTL 600 s, removed on expiration/eviction/shutdown. Re-fetching an expired ID returns 404. The framework can spool larger uploads to temporary disk files; the endpoint closes each upload immediately after bounded reading, including errors. No permanent customer-audio storage is implemented. One worker/inference at a time bounds CPU pressure; add authentication, request-rate control, isolation and deployment review before any authorized shared use.

Default CORS allows only `http://localhost:5173` and `http://127.0.0.1:5173`. Set comma-separated explicit `QUANTUM_CORS_ORIGINS` before startup when necessary; wildcard is rejected. Service binds to localhost through the provided scripts. No public deployment has been performed.
