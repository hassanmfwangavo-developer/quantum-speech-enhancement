## Current update — December 4, 2026

Genuine unchanged-ft_v1 CPU streaming is now implemented as `deepfilter_ft_v1_streaming` in the isolated runtime. All 145 tests passed. Full stream throughput is 2.603×; dedicated controlled/paced maxima are 47.360/52.945 ms, with a separate 62.772 ms benchmark outlier. Under 30 ms and 5× full-stream targets remain unmet. RNNoise remains the default. Eight bounded FLEURS clips and local CPU ASR were obtained with approval; preliminary diagnostics do not establish representative acceptance. No final QI clip was accessed. Model/ASR binaries and downloaded recordings are excluded from Git/delivery. See the [current integration guide](../docs/STATEFUL_STREAMING_GUIDE.md) and its linked dated reports. Earlier phase claims below are historical, including older no-supplier/no-ASR statements and latency successes.

<!-- CURRENT_STATEFUL_UPDATE_END -->

# Quantum speech enhancement — final team handoff

Current latency rescue (2026-11-28): the explicit legacy profile with 10 ms callers achieved the observed under 30 ms target; modern RNNoise remains the default. All 120 tests passed. See the [current report](../reports/LATENCY_RESCUE_REPORT.md) for quality, licensing and validation limits. Earlier phase measurements below are historical.

Gloria's CPU pipeline, CLI and backend are implemented. The working neural engines are RNNoise streaming and DeepFilterNet3 file inference. Contract version remains **1.1**, service/package **0.2.0**. The independent implementation is ready for team integration; official acceptance is still gated by measured latency, rights, representative speech, supplier model and target server verification.

| Owner | Start here | Required next input |
|---|---|---|
| Hassani Mfwangavo | [frontend](frontend/README.md), Open API, actual HTTP responses, fetch example | Connect the dashboard and show fallback/readiness/metric distinctions |
| Claverfred Mhidze | [model](model/README.md), manifest/license/vector templates, acceptance script | Explicitly licensed low-delay CPU model and real test vectors |
| Wilson Mathias Magesa | [evaluation](evaluation/README.md), [acceptance report](../reports/FINAL_ACCEPTANCE_REPORT.md) | Private paired evaluation/production ASR, license and adoption decisions |
| Gloria Beneth Mbilinyi | [demo](demo/README.md), [presentation guide](../docs/DEVELOPER_PRESENTATION_GUIDE.md), [deployment](deployment/README.md) | Collect consented development speech; coordinate target-server execution |

From the project root on Windows:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe cli.py models
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Set CPU thread variables to one as shown in the demo guide. Use `scripts/setup.ps1` only when dependencies/native assets need provisioning; it does not authorize commercial use of unresolved weights. Offline operation requires dependencies and model assets already present. No model binaries, environment, private recordings or credentials are transferred.

Reproduce final performance with `scripts/final_benchmark.py` (short, one-core, three alternating repeats), and filter/mix investigations with `scripts/final_experiments.py`. These intentionally regenerate **only** `reports/final/` evidence. Historical Phase 1/2 evidence remains separate. Archive a received final report before any new benchmark run. Actual results and limitations are in [FINAL_BENCHMARK_REPORT](../reports/FINAL_BENCHMARK_REPORT.md).

Replacement model: copy the reviewed artifact into ignored `models/`, validate its manifest/hash/license/vectors, execute `scripts/accept_model.py`, then use the Python streaming interface with `PipelineConfig(model='onnx', model_path=...)`. This is an integration interface, not a claim that Claverfred's model has been delivered. Roll back by selecting the existing RNNoise adapter and its recorded asset hash, subject to the same license gate.

Private evaluation stays on Quantum's authorized infrastructure, with frozen settings and aggregate exports only. Its official clips never enter development, training, tuning, augmentation or model selection. There is no remote Git configured and no remote push was performed.
## Latency rescue update — 2026-11-28

The current entry point is the [latency rescue report](../reports/LATENCY_RESCUE_REPORT.md): the explicit legacy profile with 10 ms callers achieved the local strict 30 ms target, 14.862× file throughput and 15.366× streaming throughput. All 120 tests passed.

Modern RNNoise remains the default because of the quality tradeoff, weight rights and representative validation gates. Updated frontend OpenAPI and actual HTTP captures are available; the supplier model/ASR boundary is unchanged. The native build is reproducible with the approved portable compiler, which is excluded along with model weights. Linux execution, Swahili/mixed WER, official Quantum acceptance and commercial weight approval remain pending. Existing Phase 3 reports/captures remain historical evidence.
