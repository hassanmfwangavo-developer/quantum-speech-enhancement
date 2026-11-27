# Local neural assets

RNNoise: `python -m pip install --only-binary=:all: --no-deps pyrnnoise==0.4.6`.
The Windows wheel is 13,263,771 bytes; PyPI SHA256:
`f34c07815581e110a84e820e7abf452578ad6d2d8af4b4178e2541d247e2d634`.
Our adapter uses its bundled `rnnoise.dll` through ctypes, without importing its audio/plotting frontend. Missing high-level dependencies reported by `pip check` are intentional; do not use this environment's `pyrnnoise` CLI.

DeepFilterNet: run `python scripts/fetch_deepfilter.py` explicitly. It retrieves the official 0.5.6 CPU executable with embedded model, no PyTorch or CUDA. Windows asset: 26,912,256 bytes; SHA256 `75e11fa16445f560cb6b021521ddb89e89270d13b83089705d98776f58fd7915`. Linux x86_64 asset: 36,417,296 bytes, hash must be recorded during Linux verification. Executable inference is file-only here. No Python DeepFilterNet wheel installation or stateful DeepFilterNet stream is claimed.

Sources: [RNNoise wheel](https://pypi.org/project/pyrnnoise/0.4.6/), [official DeepFilterNet release](https://github.com/Rikorose/DeepFilterNet/releases/tag/v0.5.6).

The code and model licensing distinction is recorded in `docs/THIRD_PARTY_LICENSES.md`. Assets and caches are excluded from Git and the source archive. ONNX manifest is an example contract, not an exported or trained model.
