# Phase 2 regression and integration results

Fresh unmodified baseline: **46 passed**; raw `baseline-tests.xml`. Final suite: **91 total, 91 passed, 0 failed, 0 errors, 0 skipped**, 5.714 s; raw `final-tests.xml`/`test_summary.json`. All execution is Windows Python 3.11.9. Linux remains pending.

Seven marked cases execute actual neural inference (original RNNoise/DFN3 plus standalone-provider/buffer and four causal chunk cases). Ten explicitly mock-marked parametrized cases cover delayed/failing engines, five-minute cheap-engine behavior, waveform ONNX contract and subprocess cancellation; additional API tests use injected providers/processors. These are distinguished from real model acceptance. No supplier ONNX/ASR inference was executed.

All original functionality/assertions remain. The original stream-duration test now supplies the explicit `stream_max_seconds=1` policy instead of using the file limit; original ONNX mock setup now supplies fake bytes/hash and runtime tensor metadata for the stricter contract. No failing assertion was deleted or skipped.

New tests cover actual causal output availability, strict target classification, all supported chunk sizes, original FIR equivalence/aliasing/phase, extended-session bounded telemetry/Python memory/state, fallback gain transition, DSP reset, dependency provisioning/integrity, caller-specific output buffers, model readiness failure, combined audio/metadata storage, pre-body admission, concurrent busy rejection, timeout/cancellation slot retention, upload/disconnect cleanup, strict supplier manifest/hash/state/types and owned child kill/reap.

The five-minute test is synthetic PCM with a cheap injected engine, not a sustained native neural stress test. It preserves state/duration and checks traced Python allocations below 2 MB, recent history/buffers and independent callers. This does not establish native RSS or production-load limits. Fallback transition tests demonstrate reduced gain-step discontinuity without repeating old speech; no subjective audibility claim is made.

All nine CLI commands/help ran; an actual Uvicorn localhost server returned health success and was stopped. Windows setup/editable 0.2.0 install/native probe/`pip check` ran successfully. Actual ASGI health/models/upload/RNNoise/download and waveform format/count checks passed; current schema/readiness/marked mock fixture are saved. Both neural engines generated Phase 2 public-fixture outputs and clean/low-volume signal comparisons. No private recordings/transcripts were used.

Two visible warnings remain: deprecated standard-library audioop (Python 3.11/3.12 target), and the selected Starlette test client's deprecated AnyIO alias. No warning was suppressed to improve results. No new source changes after this final suite require further regression runs; remaining work is review/documentation/packaging.
