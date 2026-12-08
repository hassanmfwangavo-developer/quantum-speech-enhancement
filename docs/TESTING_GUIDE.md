# Testing and independent evaluation after Phase 2

```powershell
.\scripts\setup.ps1
.\scripts\test.ps1
.venv\Scripts\python.exe -m pytest -m neural -q
.venv\Scripts\python.exe -m pytest -m mock -q
.venv\Scripts\python.exe -m pytest tests/test_phase2_api.py -q
.venv\Scripts\python.exe -m pytest tests/test_latency.py -q
.venv\Scripts\python.exe scripts/smoke_interfaces.py
.venv\Scripts\python.exe scripts/phase2_benchmark.py
```

The full suite requires both local native neural assets and Python 3.11. Missing real engines fail the actual neural tests rather than becoming successful mocks. Phase 2 results are in `reports/phase2/final-tests.xml`/`test_summary.json`; original Phase 1 evidence remains separate. Seven parametrized/marked cases execute real neural inference. Explicit mock markers and API injected providers/processors distinguish contract/failure/resource tests from neural acceptance. No actual supplier ONNX or ASR inference is claimed.

New coverage: measured criterion classification, controlled sample/chunk timestamps and 2.5/5/10/20-ms arrivals; original-vs-polyphase FIR/phase/alias checks; five-minute cheap-engine state/memory test; aligned fallback envelope and DSP reset; provider wheel hash/exact-member extraction; owned model output buffers; health/readiness failure; request/upload concurrency; worker timeout/cancellation slot retention; aggregate metadata storage; upload timeout/disconnect; strict supplier hashes/shapes/types/state/path/resource constraints; owned subprocess kill/reap.

The extended-session test uses simulated PCM and an injected cheap engine, not five minutes of native neural stress. It checks persistent caller state, duration, bounded history/buffers and Python allocation peak under 2 MB; that is not a native RSS/production-load guarantee. Actual native isolation is covered separately on short inputs. Deprecation warnings remain visible for audioop and the selected Starlette/AnyIO test client.

`scripts/phase2_benchmark.py` loads the original Git commit read-only and measures both pipelines with identical data/config/core/threads/warmup and alternating order. Use the restored Git bundle for baseline access. File initialization, sustained streaming and model-only service are separate. `evaluation/resampling_benchmark.py` provides an independent original FIR oracle. Detailed causal definitions and empirical-versus-estimated status are in `LATENCY_METHODOLOGY.md`. Do not use P95 as a hard bound.

Aligned audio scoring: `cli.py evaluate --input <ENHANCED_WAV> --reference <ALIGNED_CLEAN_WAV>`. SNR uses absolute waveform error; SI-SDR fits scale. Neither lower amplitude nor a cleaner spectrogram proves intelligibility. Active-region level checks and synthetic low-volume checks are labeled separately from real soft speech. No subjective listening panel was performed.

For consented local data use `data/recording_kit/README.md`, invented prompt sheet and blank transcript/manifest templates. Record under ignored `data/local_development/`, review actual transcripts and document consent/license/provenance. No authentic multilingual recording is supplied by the kit. Keep official Quantum clips separate and locked; never tune/train/fine-tune on them.

## Wilson's private aggregate evaluation

Prepare a private JSON list with `reference`, `split` (`noisy_test`/`clean_safety`), and paired `raw_hypothesis`/`enhanced_hypothesis`, or an `audio` path plus an already-local ASR model. Optional `key_details`, `raw_details`, `enhanced_details` are dictionaries of actual startup-supplied field annotations, not invented labels.

```powershell
.venv\Scripts\python.exe scripts/evaluate_private.py --manifest <PRIVATE_MANIFEST> --output <PRIVATE_AGGREGATES_JSON> --confirm-authorized
.venv\Scripts\python.exe scripts/evaluate_private.py --manifest <PRIVATE_MANIFEST> --asr-model-dir <LOCAL_CTRANSLATE2_MODEL> --language sw --output <PRIVATE_AGGREGATES_JSON> --confirm-authorized
```

Run only on authorized private infrastructure. Export/share only approved aggregate scores; no recordings/transcripts are uploaded. Optional Faster-Whisper uses CPU int8, one thread, local-files-only, fixed beam=5/temperature=0, VAD disabled for both sides. It is a proxy until Quantum's actual recognizer is used. Automatic per-clip language detection can bias code-switch comparisons; record decoding/language settings identically.

WER uses corpus edit errors/reference words, Unicode casefold, punctuation-to-space and whitespace splitting; no translation, stemming or number spelling rewrite. Empty references are rejected; baseline WER zero makes relative reduction undefined/null. Clean WER degradation and key-detail change are percentage points. Missing clean/detail subsets remain null. Freeze configuration before the untouched official set and let Wilson decide acceptance/adoption. No WER/business/adoption result is fabricated here.


## Final Phase 3 handoff

Current implementation/evidence supersedes historical counts/timings above: [final implementation](../FINAL_IMPLEMENTATION_REPORT.md), [acceptance](../reports/FINAL_ACCEPTANCE_REPORT.md), [benchmark](../reports/FINAL_BENCHMARK_REPORT.md), [team handoff](../handoff/README.md). Final suite 106 passed,0 failures/errors/skips; actual HTTP and both neural engines verified. Strict 30 ms not achieved; representative/official WER, actual supplier model/ASR and Linux execution pending. RNNoiseweight rights remain unresolved. [Final investigation](../reports/final/LATENCY_AND_LICENSING.md) and [dependency/security review](../reports/final/SECURITY_AND_DEPENDENCIES.md) record current primary-source checks, patchedAPIdependencies and exact limitations. Use the new handoff paired evaluator for JSON/CSV/Markdown; the legacy JSON-list evaluator remains compatible.
## Latency rescue update — 2026-11-28

The combined suite passed 120 cases, with no failures, errors or skips, including all 106 original tests. Five new routine latency/integrity cases make 111 main cases; nine actual neural candidate/legacy cases in `tests_rescue` require separately provisioned assets and isolated CPU ORT. From the project root:

```powershell
work/latency-rescue/venv/Scripts/python.exe -m pytest tests tests_rescue -q --junitxml=work/rescue-recheck.xml
.venv/Scripts/python.exe -m pip check
work/latency-rescue/venv/Scripts/python.exe -m pip check
.venv/Scripts/python.exe scripts/verify_latency_rescue.py
```

The main venv intentionally has no ORT. A missing optional dependency is not neural acceptance, and skipped cases are not verified inference. To reproduce the isolated environment, create a Python 3.11 venv under ignored work and install main/API/test requirements plus `requirements-latency-rescue.txt`. This session reused unchanged main packages through an isolated `.pth`, adding only ORT/flatbuffers/protobuf. Environment evidence is in `reports/latency_rescue/dependency_checks.json`.

Provision legacy using `docs/LEGACY_RNNOISE_BUILD.md`; fetch the small pinned ONNX models explicitly with `scripts/fetch_neural_candidate.py`. Benchmark using `scripts/benchmark_latency_rescue.py` and `--output-dir work/rescue-recheck` to preserve delivered evidence. It defaults to three short repeats per clock/chunk. `scripts/compare_rescue_quality.py` includes the actual DeepFilterNet file baseline, not streaming acceptance. The report retains the intermediate wrong-environment failure and states current verification scope.

## Live pipeline WER and demo machine timing — 2026-12-07

Both scripts talk to the running service (`scripts/run.ps1`, with the `QUANTUM_ASR_MODEL` you will use), so they measure what the dashboard does, not an offline re-implementation. Results go to `results/` (gitignored); only aggregate scores are written, never transcripts.

**Live pipeline WER** — every clip goes enhance → download → transcribe before & after through HTTP. A clip where the service fell back to unprocessed audio is counted and makes the run exit with code 2. QI and official evaluation folders are refused (development data only).

```
python scripts/measure_live_wer.py --demo-samples --safety --language en      # smoke check, public clip
python scripts/measure_live_wer.py --data data/sim_v1/dev --safety --limit 100  # real measurement
```

**Demo machine timing** — run on the demo laptop itself, plugged in. Records CPU/RAM/power (no hostname or user name), times each engine in process (10 ms call P50/P95/P99, file and stream speed, maximum observed latency) and the service over HTTP (enhance on the demo clip and a 30 s clip, transcribe before & after), then checks latency < 30 ms, RTF ≤ 0.2 and transcription well inside the 90 s service timeout.

```
python scripts/measure_demo_machine.py --label demo-laptop
```
