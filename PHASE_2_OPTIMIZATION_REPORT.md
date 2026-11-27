# PHASE 2 OPTIMIZATION REPORT

Project: Quantum Speech Enhancement System, Tanzania IndabaX 2026. Scope: Gloria Beneth Mbilinyi's CPU audio pipeline/Python ML/integration responsibilities. Completed on the authorized Windows project using Python 3.11.9 and the existing `.venv`; package/service 0.2.0, API contract 1.1. No training/fine-tuning, complete frontend, paid service, GPU/CUDA, VM/WSL installation, administrator/system changes, private data upload or remote push occurred.

## Result and acceptance

The updated implementation runs both actual neural engines, preserves the original interfaces/fixtures/history, passes **91 tests**, and has a clean dependency check. Measured paired file and sustained-stream throughput exceed 5x on one verified logical CPU. **Less-than-30-ms total audio latency was not achieved.** RNNoise embedded-weight rights/provenance, representative multilingual/recognition testing, future supplier model acceptance, Linux execution and startup adoption remain explicit pending/blocking items.

This is a tested local prototype, not a production readiness declaration. Original Phase 1 benchmark/test evidence remains unchanged, and the original five commits remain ancestors of this branch. Fresh baseline was established before implementation changes: 46 tests passed; original `pip check` failed for three unused frontend dependencies. No completion percentage is inferred from file count.

## 1. Defects and reliability issues fixed

* Added reproducible causal sample/chunk arrival-to-output-return measurement, independent delayed-engine oracles, actual RNNoise chunk cases, residual correlation and a real paced run. Corrected acceptance to use the verified measured criterion rather than only a pre-compute structural number. Caller batching, alignment, native delay, inference, API duration and empirical estimates are distinct; P95 is not a hard guarantee.
* Replaced zero-insertion/full-rate lfilter execution with finite-history/phase polyphase FIR, retaining the original design/length and measured anti-alias/duration behavior. Reduced concatenations, used a dry-delay ring and bounded recent telemetry.
* Separated 60-s file/upload validation from stream lifetime (`stream_max_seconds=None` by default, optional explicit policy). Multi-minute calls retain caller state with bounded buffers/history. Fixed DSP fallback reset. Runtime fallback applies a conservative current-dry gain transition without repeating old speech and is explicitly identified as unenhanced passthrough.
* Reused RNNoise input/output buffers and ctypes pointers while retaining owned returned arrays. Corrected denoiser timing to exclude fallback/postprocessing. No independently proven model-only inference gain is claimed.
* Migrated the exact verified native RNNoise asset, removed only the unused provider distribution from this `.venv`, added hash-pinned exact-member offline/online provisioning, verified fresh extraction/inference, and made `pip check` clean. Wheel layout was corrected using actual artifact inspection, not assumed packaging paths.
* Added pre-body request/upload admission, one-job fail-fast concurrency, whole-upload/job deadlines, cancellation signaling with slot retention until work exits, child kill/reap, combined serialized audio+metadata storage caps and actual-inference readiness. Existing API endpoint/response keys remain, with additive contract/readiness fields and documented 408/429/499/504 behavior.
* Added supplier artifact SHA256/path/size checks, positive integer/static waveform/state constraints, runtime name/shape/type validation, finite atomic state updates, explicit CPU provider and bounded manifest/state/model limits. The example remains a placeholder; no actual Claverfred artifact was integrated.

## 2. Measured performance improvement and variability

Primary paired method: actual original Git source `0f7ca635688934eb97bcedd70787f1019e6ebfc7`, same verified binary/input/wet/gain/filter/core/threads, one warmup each, three alternating-order repeats. Hardware: AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD, Windows Windows-10-10.0.26200-SP0, six physical/twelve logical CPUs, about 16 GB RAM. Affinity [0] verified; OMP/OpenBLAS/MKL/Rayon all 1. Short 2.690625-s English-digit/synthetic-noise workload; no extended native CPU stress. No temperature measurement was made.

| Metric | Original paired source | Phase 2 |
|---|---:|---:|
| File throughput / RTF | 6.8999x / 0.144930 | 7.4627x / 0.134000 |
| Sustained-stream throughput / RTF | 6.7070x / 0.149099 | 7.8209x / 0.127863 |
| Model-adapter-only mean | 0.8672 ms | 0.8762 ms |
| Max sampled process RSS | 99,840,000 bytes | 99,938,304 bytes |
| Aligned SNR / SI-SDR | 8.426170 / 7.773354 dB | 8.426155 / 7.773335 dB |

Observed file improvement **8.16%**, stream improvement **16.61%**. Resampling-only approximately 2x; max FIR difference 2.09e-07, whole neural output max difference one PCM16 LSB (0.0000305176). Output remains 21,525 samples, mono/8 kHz/PCM16, zero clipping in this fixture. No shorter filter or hidden amplitude trick was used to meet latency.

These are finite observations, not guaranteed improvements. Historical 5.1304x, fresh baseline 8.3328x and paired legacy 6.8999x show substantial environmental variation. Intermediate run file/stream ratios 1.1070/0.9989 are retained; model-only service did not demonstrate a speedup. File comparison includes the legacy explicit-asset lookup branch after provider removal. Do not attribute cross-time differences solely to DSP optimization. See `reports/phase2/BENCHMARK_COMPARISON.md` for all timing percentiles, assumptions and raw evidence links.

## 3. Was less-than-30-ms genuinely achieved?

**No.** Fixed signal alignment remains native 20 ms plus FIR 2.5 ms. Fixed-feed frame/caller batching gives conservative structural estimates of 32.5 ms for 2.5/5/10-ms chunks and 42.5 ms for 20-ms chunks, before compute. Controlled final observed live maxima: 2.5 ms input → 33.880 ms output latency, 5 ms input → 33.973 ms output latency, 10 ms input → 34.108 ms output latency, 20 ms input → 45.791 ms output latency. The actual paced 10-ms run observed **35.523 ms** maximum.

Source analysis and reproducible sample-index/timestamp tests do not support subtracting model delay from real frame accumulation. Capture/chunk readiness, lookahead/waveform lag, group delay, compute, EOS and process return are separated. Signal trimming never changes recorded availability time. P95 compute remains an estimate only; the classifier uses the strict maximum observed live result with verified alignment and no fallback, scoped to that finite run. Device/network/production scheduling remain unverified. See `docs/LATENCY_METHODOLOGY.md`.

Lower-delay investigation found source-level legacy RNNoise differences but no verified compatible Windows artifact/weight-rights clearance; no compiler was available on PATH. GTCRN CPU/ONNX streaming and its 16-kHz/512-window/256-hop front end were inspected, but complete sub-30-ms Windows/telephone performance and checkpoint rights were not established. No extra framework or uncertain replacement was adopted. Current working engines are preserved.

## 4. Does >=5x single-core throughput remain achieved?

**Yes for the primary local finite run:** file 7.4627x and sustained stream 7.8209x on one verified allowed logical CPU. This is not unrestricted multicore evidence or exclusive-core/sustained production acceptance. Repeat lists, RSS samples, timing percentiles and thread/affinity settings are retained. The normal CLI benchmark also executed with the corrected classifier (`reports/phase2/cli_benchmark.*`).

## 5–6. Original functionality and new tests

Original regression baseline **46 passed**; final **91 total / 91 passed / 0 failed / 0 errors / 0 skipped**, 5.714 s. All original assertions remain; the stream policy test explicitly selects the new stream lifetime field, and the original ONNX mock now supplies fake artifact/hash/runtime metadata for the stricter contract. No failures were deleted, hidden or skipped.

Seven marked cases execute actual neural inference; ten explicitly mock-marked parametrized cases and additional injected API tests prove contracts/failure/resource behavior. The five-minute cheap-engine test checks bounded Python allocations (<2 MB), telemetry, state, sample count, flush/reset/isolation without prolonged neural stress. Real native session isolation and four actual causal chunk cases are short. No actual supplier ONNX/ASR inference is claimed.

New coverage includes latency classification/causal arrival clocks, polyphase FIR/phase/alias equivalence, extended streaming and fallback transitions, DSP reset, provider checksum/extraction and native ownership, model readiness, concurrent API pre-allocation limits, cancellation/timeout slot retention, upload disconnect/deadlines, metadata storage accounting, strict supplier tensors/hash/resource limits and owned-child cancellation cleanup. All CLI subcommands/help and actual Uvicorn localhost health smoke ran; current ASGI health/models/upload/native enhancement/download and output format/count checks passed. Setup/editable 0.2.0/native probe and `pip check` succeeded. Visible audioop/Starlette-AnyIO warnings are documented.

## 7. Startup-data-dependent requirements

Official >=20% relative noisy WER improvement, <=1 percentage point clean-WER degradation, >=15 percentage point key-detail improvement, production ASR compatibility and Wilson's adoption decision remain pending real references/labels/authorized evaluation. No official clip was accessed, uploaded, trained on, tuned on or used for development/model selection. The local aggregate evaluator remains available on private infrastructure.

No local multilingual recordings were available. Small public FLEURS Swahili/English retrieval returned HTTP 500/501; no large dataset or ASR model was downloaded. The consented recording kit supplies invented Swahili/English/mixed prompts, a guide, blank transcript/manifest templates and private folder structure, not authentic speech/reference observations. Actual transcripts must be reviewed from recordings and kept separate from the locked official set.

Additional English-digit clean/low-volume comparisons are measured, not multilingual proof. Synthetic -20-dB active-region level changed about -0.13 dB (RNNoise) and -5.47 dB (DeepFilterNet); the latter warrants representative review. No listening panel/audibility or word-loss judgment was made. `reports/phase2/MULTILINGUAL_EVALUATION_REPORT.md` and `audio_quality.json` retain SNR/SI-SDR/clipping/count/level findings. Public Phase 2 audio derivatives and attribution are included, with original examples preserved.

## 8. Claverfred-dependent requirements

Actual licensed/versioned model bytes/hash, waveform or explicit feature definition, recurrent state, measured delay/lookahead, test vectors and validation evidence must be delivered by Claverfred. The adapter now enforces static finite waveform/state contracts and CPU settings, but remains mock/contract-tested only. Spectral/feature models may need a different verified adapter. No training/fine-tuning/export or successful actual supplier integration is claimed.

## 9. Hassani integration readiness

**Hassani can begin local frontend integration** through preserved endpoints/keys, explicit contract 1.1/service 0.2.0, current OpenAPI and a clearly marked example fixture. Guides specify readiness versus service health, fallback versus enhanced output, preview units, expiry, resource busy/deadline/cancellation errors and localhost/CORS. One job/two uploads/eight requests and combined audio+serialized metadata storage limits are verified. This is not public/production deployment authorization or a completed frontend.

## 10. Linux execution

**Pending.** WSL read-only inventory returned E_ACCESSDENIED; no authorized accessible Linux runtime was available. No VM/Docker/WSL/system installation occurred. Both pinned Linux provider archive member paths were inspected using 128-KiB range reads, but inference/tests/ABI/performance were not executed on Linux. Updated normal-user setup/offline/deployment commands and acceptance instructions are supplied.

## 11. Licensing and dependency status

`pip check` is now genuinely clean (`No broken requirements found.`); the unused provider frontend is absent. Existing verified local native asset was migrated, then fresh pinned-wheel extraction and actual inference were reproduced. Runtime setup provisions only the binary member and verifies its hash; no unused large packages were installed. Exact versions, hashes and package relationships are in `reports/phase2/dependency_verification.json`, native reproduction and asset inspection reports.

**RNNoise embedded-weight rights and exact trained-weight provenance remain unclear and block commercial adoption/redistribution.** A library BSD license or wrapper Apache license is not assumed to license weights. DeepFilterNet upstream explicitly covers code and weights under MIT/Apache-2.0; its current adapter is file-only. FSDD source/modified audio uses CC BY-SA 4.0 attribution/share-alike; source application licensing remains an owner decision. No uncertain native/model binary is in Git/source ZIP/bundle. Primary evidence and lower-delay candidate limits are in `docs/MODEL_LICENSING_REVIEW.md`.

## 12–13. Git preservation and publication

Branch remains `feature/audio-pipeline`; all original five commits are preserved. Repository-local author remains the previously confirmed Gloria Beneth Mbilinyi identity, with no global identity change. At this pre-documentation snapshot: 12 genuine commits, HEAD `f43bf622a5a4044bf0ec343c7a03d1c43776aed6`. The final documentation/evidence commit follows. Final actual count/full HEAD/log, clean working tree, original-ancestor check, bundle verification and archive hashes are generated **after** that commit in the delivered Phase 2 manifest and the downloaded report's post-commit appendix. This avoids pretending a committed report can contain its own commit hash.

No remote was configured/created/connected, no source/model/dataset was uploaded, no credentials were requested and **nothing was pushed remotely**. Only local incremental commits were made. The source ZIP excludes `.venv`, model binaries, caches, work outputs and private data; the separately verified bundle preserves the full history. Original deliverables/audit and benchmark evidence are retained separately.

## Exact local commands and team handoff

```powershell
Set-Location 'C:\Users\Public\classtasks\quantum-speech-enhancement'
.\scripts\setup.ps1
.\scripts\test.ps1
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe cli.py models
.venv\Scripts\python.exe cli.py enhance --input samples/development_noisy.wav --output outputs/enhanced.wav --model rnnoise
.venv\Scripts\python.exe scripts/phase2_benchmark.py
.\scripts\run.ps1
```

Gloria: inspect actual before/after audio/results and rerun bounded local checks as needed. Hassani: `docs/API_INTEGRATION_GUIDE.md`, localhost Swagger and `reports/phase2/openapi.json`. Claverfred: `docs/MODEL_INTEGRATION_GUIDE.md` and example manifest. Wilson: private aggregate evaluation only after configuration freeze and reference/ASR access. Linux operator: `docs/LINUX_DEPLOYMENT.md`, with actual execution still pending. New consented development recordings: `data/recording_kit/README.md`; never reuse the locked startup set for development.

Remaining substantive work: verified lower-delay neural artifact and causal acceptance; RNNoise rights/provenance clarification or an explicitly licensed replacement; representative multilingual/soft-speech/listening/ASR/business tests; actual supplier ONNX integration; Linux/server execution and authorized production authentication/load/adoption review. No acceptance result is fabricated or inferred solely from code/file count.
