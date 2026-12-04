## Current update — December 4, 2026

Genuine unchanged-ft_v1 CPU streaming is now implemented as `deepfilter_ft_v1_streaming` in the isolated runtime. All 145 tests passed. Full stream throughput is 2.603×; dedicated controlled/paced maxima are 47.360/52.945 ms, with a separate 62.772 ms benchmark outlier. Under 30 ms and 5× full-stream targets remain unmet. RNNoise remains the default. Eight bounded FLEURS clips and local CPU ASR were obtained with approval; preliminary diagnostics do not establish representative acceptance. No final QI clip was accessed. Model/ASR binaries and downloaded recordings are excluded from Git/delivery. See the [current integration guide](../docs/STATEFUL_STREAMING_GUIDE.md) and its linked dated reports. Earlier phase claims below are historical, including older no-supplier/no-ASR statements and latency successes.

<!-- CURRENT_STATEFUL_UPDATE_END -->

# Local CPU assets (excluded from Git/source archives)

RNNoise is provisioned as a native library plus `runtime.json`, without installing the provider's unused frontend dependencies:

```powershell
.venv\Scripts\python.exe scripts/provision_rnnoise.py --download
# Offline, using the pinned platform wheel already obtained:
.venv\Scripts\python.exe scripts/provision_rnnoise.py --wheel <LOCAL_PLATFORM_PROVIDER_WHEEL>
# Migration only: existing verified Windows 0.4.6 provider installation:
.venv\Scripts\python.exe scripts/provision_rnnoise.py --from-installed
```

The Windows 0.4.6 provider wheel is 13,263,771 bytes, SHA256 `f34c07815581e110a84e820e7abf452578ad6d2d8af4b4178e2541d247e2d634`. Its native DLL is 14,825,472 bytes, SHA256 `2ed431c1e2924d7f8c0e2b785d8f3a55a84b9cdda649b0e7a82392636244ec1d`. The script validates the wheel, extracts one exact library member into ignored local storage, checks native identity, records provenance and verifies actual inference. Existing installed-provider migration was verified without a download; a fresh verified-wheel extraction was also tested. After migration, setup removes only the provider distribution from this dedicated `.venv`, and `pip check` is clean.

Linux assets and hashes are pinned in `audio_pipeline/native_assets.py`; archive paths were inspected, but Linux inference remains pending. Local provisioning is not a model-license grant: RNNoise embedded-weight commercial/redistribution rights remain unclear. Do not put any uncertain asset into Git or share it without authorization. See `docs/MODEL_LICENSING_REVIEW.md`.

DeepFilterNet: `python scripts/fetch_deepfilter.py` explicitly downloads an official 0.5.6 CPU executable with embedded DeepFilterNet3. Windows: 26,912,256 bytes, SHA256 `75e11fa16445f560cb6b021521ddb89e89270d13b83089705d98776f58fd7915`; Linux x86_64: 36,417,296 bytes, hash recorded during target verification. This is a file adapter with cancellation/deadline child cleanup, not a live Python DFN stream. No PyTorch/CUDA/FFmpeg is required.

Sources: [pinned provider](https://pypi.org/project/pyrnnoise/0.4.6/), [official DeepFilterNet release](https://github.com/Rikorose/DeepFilterNet/releases/tag/v0.5.6). Supplier ONNX JSON is an example with a zero-hash placeholder, not an exported model. Actual artifacts and metadata must come from Claverfred and pass the model integration contract.
## Latency rescue update — 2026-11-28

Explicit `rnnoise_legacy` requires a separately built, verified Windows AMD64 DLL under ignored `models/rnnoise_legacy/`, plus `runtime.json`. There is no automatic download or baseline change. See the [build/provision guide](../docs/LEGACY_RNNOISE_BUILD.md) and [source hash manifest](../handoff/model/legacy-source-manifest.json).

Expected DLL: 118,272 bytes, SHA256 `428e9302016afa74748eb8e5cc8aefdc3a79e3be827d6b6fc6d7f5f1e0ae3ba8`. The runtime checks integrity before loading. Historical weights are not commercially cleared; no model binary is redistributed. DPDF/Call ONNX assets remain explicit isolated experiments under ignored work. Tested runtime pins, quality decisions and licenses are in the [comparison](../reports/NEURAL_CANDIDATE_COMPARISON.md).
