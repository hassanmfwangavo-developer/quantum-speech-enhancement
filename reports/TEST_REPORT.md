# Actual test report — 27 November 2026

Executed in the directly accessed Windows environment, Python 3.11.9, using the existing dedicated `.venv`. Linux execution is pending. No Quantum/customer recordings were accessed.

`python -m pytest --junitxml=reports/test-results.xml -q`

| Result | Count |
|---|---:|
| Total / passed | 46 / 46 |
| Failed / errors / skipped | 0 / 0 / 0 |
| Actual neural integration | 2 |
| Explicit injected/mock contract tests | 3 |
| API integration tests | 2 |
| Controlled performance test | 1 |
| Other signal/configuration/scoring checks | 38 |

Final suite duration: 3.280 seconds. Raw evidence: `test-results.xml` and `test_summary.json`.

Real model tests execute RNNoise and official DeepFilterNet3 locally, test output format/duration, and exercise isolated streaming RNNoise sessions. RNNoise also executes with Python socket connection methods blocked. Fake ONNX runtime tests prove waveform/recurrent-state contract behavior only. No ONNX enhancement inference or ASR inference was executed.

The first DeepFilterNet integration run exposed tail loss: `-D` removed 1440 samples without replacing the tail. The adapter now supplies four zero hops before inference, validates bounded native output and trims to the exact original length. Subsequent real inference and final tests pass. Streaming flush also drains preprocessing state.

`python scripts/smoke_interfaces.py` executed all nine CLI subcommands plus help, scored a clearly artificial text fixture through the private aggregate evaluator, and started a real single-worker Uvicorn server on an ephemeral localhost port. An actual HTTP health request returned ok; the process was then terminated. See `interface_smoke.json`. Editable package import and the installed `quantum-audio --help` command were checked from outside the project directory. `scripts/setup.ps1` successfully reused the environment and completed dependency/import verification after fixing the build-temp path issue.

Warnings remain visible: `audioop` is deprecated (not used on Python 3.13+) and the selected Starlette test client references a deprecated AnyIO alias. No warning is represented as a neural failure or silently suppressed. Full Linux setup, target server tests, real optional ONNX/ASR, Swahili preservation and startup evaluation remain pending.

Final API verification also covers oversized chunked multipart input without Content-Length: the body is capped before parser/temp-spool allocation, and returns HTTP 413.
