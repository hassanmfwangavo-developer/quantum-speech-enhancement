# Verified candidate investigation

Investigation date: 27 November 2026. This document distinguishes upstream support from execution in the accessed Windows environment.

| Property | RNNoise | DeepFilterNet |
|---|---|---|
| Selected runtime | Native library from pyrnnoise 0.4.6 wheel; official C ABI via ctypes | Official Rust/tract deep-filter 0.5.6 CPU executable, embedded DeepFilterNet3 ONNX submodels |
| Python 3.11 | Actual inference verified; high-level pyrnnoise frontend not imported | Executable adapter verified from Python 3.11.9; Python DFN/PyTorch bindings not installed |
| Native audio | 48 kHz mono float values in int16 amplitude units | 48 kHz mono PCM WAV file |
| Frame/hop | C ABI verifies 480 samples / 10 ms | Runtime reports native 480-sample hop; upstream 960-sample window |
| Model delay | 960 samples / 20 ms source-derived and confirmed by binary cross-correlation | Executable `-D` removes 1440 samples / 30 ms; runtime logs lookahead 2. File-only verification, live streaming unavailable |
| End-to-end target | FIR + frame accumulation + compute exceeds 30 ms in the report | No total live-stream measurement; model/file workflow cannot establish target |
| Asset sizes | Windows wheel 13,263,771 bytes; installed native DLL 14,825,472 bytes (includes embedded weights, not a standalone model-size measurement) | Windows executable 26,912,256 bytes including runtime/model, not a standalone weight size |
| Windows | Actual x86_64 initialization, inference, streaming, flush and offline checks | Actual x86_64 initialization and file inference; tail padding needed before `-D` |
| Linux | Maintainer offers x86_64 and aarch64 wheels; not executed here | Official Linux CPU binaries available; not executed here |
| Streaming | Stateful native per-frame execution implemented | Adapter explicitly file-only; no per-chunk reset emulation |
| Licenses | Native code BSD-3-Clause; packaging Apache-2.0; current weights clarification pending upstream | Upstream explicitly dual-licenses code and weights MIT/Apache-2.0 |

DeepFilterNet upstream offers original DeepFilterNet, DeepFilterNet2 and DeepFilterNet3 models. The actual binary log identifies DeepFilterNet3 in this release; no assumption is made from older README defaults. Official Python installation needs CPU torch/torchaudio and compatible libdf, with CPython 3.11 wheels available for deepfilterlib 0.5.6. We chose the smaller official executable path rather than download that larger Python stack. No Python-binding installation failure is fabricated and no custom ONNX export is claimed: tract executes upstream embedded ONNX submodels, independently of our unverified supplier waveform adapter.

RNNoise's recurrent model is the default streaming candidate because its native Windows runtime works, sessions preserve state, and measured one-core throughput is suitable for the prototype. Selection remains provisional: no representative Swahili/English validation or startup ASR results exist. DeepFilterNet produced better aligned development SNR in the tiny digit fixture but its whole-file adapter has higher launch/load overhead and no supported live-stream contract here. Do not tune on the locked startup evaluation set.

Sources: [official RNNoise C header](https://github.com/xiph/rnnoise/blob/main/include/rnnoise.h), [official RNNoise source](https://github.com/xiph/rnnoise/blob/main/src/denoise.c), [maintainer binding](https://github.com/pengzhendong/pyrnnoise), [pinned wheel](https://pypi.org/project/pyrnnoise/0.4.6/), [official DeepFilterNet documentation](https://github.com/Rikorose/DeepFilterNet), [0.5.6 release](https://github.com/Rikorose/DeepFilterNet/releases/tag/v0.5.6), [official Python requirements](https://github.com/Rikorose/DeepFilterNet/blob/main/DeepFilterNet/pyproject.toml), [model license clarification issue](https://github.com/xiph/rnnoise/issues/284).

Hashes of actually used local binaries are recorded in `reports/model_assets.json`. Revalidate delay, safety and model identity after replacing either asset.

## Phase 2 update

The same verified RNNoise binary now runs from standalone hash-pinned local asset storage; pyrnnoise frontend packaging is no longer installed. `pip check` is clean. Actual 2.5/5/10/20-ms causal tests and a paced run confirm the current pipeline still does not meet 30 ms. Lower-delay legacy RNNoise source and GTCRN CPU streaming were investigated without installing more frameworks or adopting unverified assets; details and rights blockers are in `MODEL_LICENSING_REVIEW.md`. Historical Phase 1 rows above describe the original provisioning/investigation; current deployment follows `models/README.md`.
