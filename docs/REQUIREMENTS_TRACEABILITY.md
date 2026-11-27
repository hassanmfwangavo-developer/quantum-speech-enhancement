# Requirements traceability

| ID | Implementation | Verification | Status / limits |
|---|---|---|---|
| FR01 ingestion | `audio_pipeline/ingestion.py` | `tests/test_audio.py`, end-to-end neural tests | WAV, arrays, PCM bytes and stream chunks implemented |
| FR02 validation | `ingestion.py`, `config.py`, `exceptions.py` | malformed WAV, truncation, unsupported rates/channels, NaN, limits, silence/clipping tests | Strict and conversion modes; only documented PCM formats |
| FR03 preprocessing | `preprocessing.py` | stream partition/isolation tests | Persistent gentle high-pass/DC rejection, fixed gain, clipping guard; no adaptive loudness control |
| FR04 resampling | `resampling.py` | duration, stateful partition equivalence, alias rejection and impulse alignment tests | 8/16/48 kHz only; streaming filter delay explicitly reported |
| FR05 simulation | `noise_simulation.py`, `scripts/verify_demo.py`, `samples/manifest.json` | `test_simulation_metrics.py`, generated development pairs | Synthetic environment approximations; G.711 and packet loss implemented; no real environmental dataset |
| FR06 neural engines | `denoisers/rnnoise.py`, `deepfilter.py` | real local engine tests and demo report | RNNoise streaming; DeepFilterNet executable file adapter; Python DFN binding not installed; model selection provisional |
| FR07 preservation | delayed wet/dry mix in `streaming.py`, gain/clipping guard | delayed fake engine alignment and fallback tests; public speech outputs | No intentional speech generation; language preservation/WER unverified |
| FR08 replacement model | `denoisers/onnx_engine.py`, manifest, model guide | fake-runtime contract test only | Compatible actual ONNX model and CPU runtime verification pending |
| FR09 streaming | `streaming.py` | partial frames, tail duration, random chunk boundaries, state isolation, reset/close, limits, actual RNNoise | RNNoise only for neural streaming; conservative total latency exceeds target |
| FR10 reusable API | `pipeline.py`, public package exports | actual array/file/PCM and stream tests; CLI smoke | Structured measured/derived/unavailable fields |
| FR11 CLI | `cli.py` | command smoke checks and parser help | inspect, validate, enhance, batch, simulate, models, benchmark, evaluate, transcript WER |
| FR12 backend | `api/main.py` | `tests/test_api.py`, localhost server smoke | Local upload/download/metrics/benchmark, bounded memory, CORS; no frontend or streaming WebSocket |
| PR01 latency <30 ms | `evaluation/benchmark.py` | one-core 10 ms chunk benchmark + source-derived fixed delays | See actual report; compute time alone is not total latency |
| PR02 >=5x one core | benchmark affinity/thread configuration | actual benchmark report | Hardware/environment specific, no Linux claim |
| PR03 >=20% WER reduction | `wer.py`, private evaluator | known-answer unit tests only | Official paired transcripts and ASR unavailable |
| PR04 clean WER <=1 pp loss | private evaluator | scoring interface tests | Pending clean-safety dataset/ASR |
| PR05 key details >=15 pp | `key_details.py`, private evaluator | known-answer scoring test | Pending startup reference annotations and hypotheses |
| PR06 startup adoption | private evaluation interface | Wilson's private test | Pending startup decision |
| GOV privacy | ignore rules, memory store, governance guide | tracked-file review; upload filename/cleanup tests | No private data received/uploaded |
| OPS offline CPU | ctypes local library, executable and setup scripts | Python socket-disabled RNNoise test; local executable inference | Assets installed online once; Linux separately pending |
| OPS history/delivery | local feature branch, commits, ZIP and bundle | Git status/log/bundle verification | No remote repository or push |

Detailed counts and measured values are in `reports/TEST_REPORT.md`, `reports/BENCHMARK_REPORT.md` and `reports/IMPLEMENTATION_REPORT.md`; this matrix does not assign a completion percentage from file count.
