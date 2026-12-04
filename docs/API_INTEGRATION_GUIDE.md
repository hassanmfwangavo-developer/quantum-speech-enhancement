## Current update — December 4, 2026

Genuine unchanged-ft_v1 CPU streaming is now implemented as `deepfilter_ft_v1_streaming` in the isolated runtime. All 145 tests passed. Full stream throughput is 2.603×; dedicated controlled/paced maxima are 47.360/52.945 ms, with a separate 62.772 ms benchmark outlier. Under 30 ms and 5× full-stream targets remain unmet. RNNoise remains the default. Eight bounded FLEURS clips and local CPU ASR were obtained with approval; preliminary diagnostics do not establish representative acceptance. No final QI clip was accessed. Model/ASR binaries and downloaded recordings are excluded from Git/delivery. See the [current integration guide](STATEFUL_STREAMING_GUIDE.md) and its linked dated reports. Earlier phase claims below are historical, including older no-supplier/no-ASR statements and latency successes.

<!-- CURRENT_STATEFUL_UPDATE_END -->

# API integration guide for Hassani — contract 1.1

Service 0.2.0, base `http://127.0.0.1:8000`. Start `scripts/run.ps1` / `sh scripts/run.sh`; Swagger `/docs`; live OpenAPI `/openapi.json`; recorded Phase 2 schema `reports/phase2/openapi.json`. This is a local backend, not a complete frontend or public deployment.

| Method | Endpoint | Preserved request/response contract |
|---|---|---|
| GET | `/api/health` | `status=ok` means service available; check new `neural_ready`, `default_model_ready`, `readiness_age_seconds`, `processing_busy`, `contract_version` separately |
| GET | `/api/models` | `models`, `default`, selection status; models advertise `available/ready` only after a real initialization/inference probe |
| POST | `/api/audio/inspect` | Multipart `file`; strict telephone metadata/warnings/bounded preview |
| POST | `/api/audio/enhance?model=auto&wet=0.8` | Multipart `file`; `id`, `audio_url`, `metrics_url`, `metadata` preserved; additive `contract_version=1.1` |
| POST | `/api/audio/benchmark?model=rnnoise` | Multipart `file`, <=5 s; controlled CPU/causal measurement JSON |
| GET | `/api/audio/result/{id}` | Enhanced 8 kHz mono PCM16 WAV; safe generated filename |
| GET | `/api/audio/metrics/{id}` | Model/timing/fallback metadata, original/enhanced envelopes, spectrograms/stats |

```javascript
const form = new FormData();
form.append('file', selectedFile);
const response = await fetch('http://127.0.0.1:8000/api/audio/enhance?model=rnnoise', {method:'POST', body:form});
if (!response.ok) throw new Error((await response.json()).detail);
const result = await response.json();
audioElement.src = 'http://127.0.0.1:8000' + result.audio_url;
const metrics = await fetch('http://127.0.0.1:8000' + result.metrics_url).then(r => r.json());
```

Do not set multipart Content-Type manually. Uploaded names are ignored. Strict file input: 8 kHz, mono PCM16 WAV, <=60 s and <=8,000,000 bytes. Model choices and wet parameter remain unchanged. Original response keys remain available; frontend readiness/version/fallback handling should consume the additive fields.

## Admission, cancellation and storage

Default ASGI admission limits: eight active HTTP requests, two admitted POST/upload requests, one expensive worker job. Admission occurs before body allocation; busy work is rejected with 429 instead of queued with retained audio. Request body cap is upload cap plus 65,536 bytes multipart overhead. Whole-upload deadline is 15 s; expensive-job deadline defaults to 20 s. Those limits bound payload concurrency, not total process RSS or hard operating-system execution time.

Timed-out/cancelled work receives a cooperative cancellation signal. Its processing slot remains occupied until its worker actually finishes; abandoned output is never stored. RNNoise file processing checks between bounded chunks. DeepFilterNet's owned subprocess is killed/reaped on cancellation/deadline. A native C call already running cannot be forcefully interrupted safely; no hard preemption guarantee is claimed. Framework upload spools are closed after bounded reading, including errors. Results/preview generation also check the job control before publication.

Results retain at most eight entries and 12,000,000 bytes **combined audio plus serialized JSON metadata**, with a 600-s TTL, eviction and shutdown cleanup. Re-fetch an expired/evicted ID returns 404. JSON is deserialized for responses, so response/native/interpreter memory remains additional to that storage budget. No permanent recording store is implemented.

Errors preserve `{'detail': ...}`: 400 malformed Content-Length, 408 upload timeout, 413 size, 422 audio/settings validation, 429 resource busy, 503 unavailable required model/runtime, 504 processing deadline. A detected disconnection can produce 499 if a response can still be sent; a cancelled transport usually receives no response. Retry 429 later with a bounded client retry policy. Aborted requests do not leave stored audio results.

## Readiness and metadata interpretation

Model probes execute actual local inference and are cached for up to 30 seconds; during active work the last snapshot can be returned with its age. A missing/unlaunchable asset is not advertised ready. Health remains 200 for a running service even when no neural model is ready. Technical readiness does not clear licensing, language preservation or production adoption.

Fail-safe enhancement may return 200 with `status='fallback'`, `fallback=true`, warnings and `output_kind='passthrough fallback (not enhanced)'`. Surface that prominently; do not label it successful neural enhancement. No speech generation/replacement is performed.

Waveforms are <=400 min/max envelope bins, not playable PCM. Spectrograms are frequency-by-time power dB matrices capped at 64x120 with Hz/second axes. Original versus enhanced preview data is bounded. Model delay, FIR delay, frame assumptions, measured adapter compute, caller batching and observed causal latency have separate meanings. Do not present file request time or a structural-plus-P95 estimate as total real-time audio delay. See `docs/LATENCY_METHODOLOGY.md`.

Default CORS permits only `http://localhost:5173` and `http://127.0.0.1:5173`; `QUANTUM_CORS_ORIGINS` accepts explicit comma-separated origins and rejects wildcard. Scripts bind localhost with one worker. Contract fixture `reports/phase2/api_response.example.json` has a clearly mocked ID/URLs and recorded public-fixture metadata; it is not a live stored result. Hassani can begin local frontend integration now, with readiness/fallback/error handling; production deployment remains a separate authorized task.

RNNoise metadata `version=0.4.6` identifies the verified native-provider release for compatibility; it is not an attested trained-weight version. Use the pinned binary hash for this implementation identity and retain the separate unresolved trained-model provenance/license status.


## Final Phase 3 handoff

Current implementation/evidence supersedes historical counts/timings above: [final implementation](../FINAL_IMPLEMENTATION_REPORT.md), [acceptance](../reports/FINAL_ACCEPTANCE_REPORT.md), [benchmark](../reports/FINAL_BENCHMARK_REPORT.md), [team handoff](../handoff/README.md). Final suite 106 passed,0 failures/errors/skips; actual HTTP and both neural engines verified. Strict 30 ms not achieved; representative/official WER, actual supplier model/ASR and Linux execution pending. RNNoiseweight rights remain unresolved. [Final investigation](../reports/final/LATENCY_AND_LICENSING.md) and [dependency/security review](../reports/final/SECURITY_AND_DEPENDENCIES.md) record current primary-source checks, patchedAPIdependencies and exact limitations. Use the new handoff paired evaluator for JSON/CSV/Markdown; the legacy JSON-list evaluator remains compatible.
## Latency rescue update — 2026-11-28

The enhance/benchmark model enum adds explicit `rnnoise_legacy`; existing endpoints, query defaults, response keys and contract 1.1 remain. `auto`/default still selects `rnnoise`. The exact verified local DLL is required; consult `GET /api/models` for readiness, `development_only` and `commercial_approval:false`. Call V4 and DPDF model names are rejected with 422 and never selected automatically.

Actual HTTP captures and updated OpenAPI are in `handoff/frontend/latency_rescue/` and `handoff/frontend/openapi.json`. [Frontend instructions](../handoff/frontend/README.md) explain profile warnings and rollback. File upload request duration is not live latency; the under 30 ms causal result applies to finite local 10 ms legacy callers, with no device/network guarantee.
