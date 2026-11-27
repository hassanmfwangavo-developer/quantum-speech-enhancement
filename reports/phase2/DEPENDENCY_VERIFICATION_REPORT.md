# Phase 2 dependency verification

The fresh Phase 1 baseline had 46 passing tests but `pip check` reported missing audiolab/matplotlib/tqdm for pyrnnoise 0.4.6. Installing unused frontend packages was rejected as unnecessary.

The actual verified Windows native library was migrated to ignored `models/rnnoise/` with pinned native SHA256 and provenance JSON. The frontend provider distribution was then removed only from this project's existing `.venv`. Native inference still passed. A pinned 13,263,771-byte provider wheel was separately downloaded once, hash-verified and extracted into a fresh ignored destination; actual inference succeeded without installing its frontend. The real wheel's `.data/purelib` member layout was verified and the provisioner corrected accordingly. Exact-member extraction and checksum failure are regression-tested.

Current Python: 3.11.9; editable application: 0.2.0. `scripts/setup.ps1` was actually rerun successfully and confirmed actual native inference. Final `pip check`: exit **0**, `No broken requirements found.`. Provider distribution installed: **False**. Exact packages and requirements are in `dependency_verification.json`, root requirements files and pyproject extras.

No PyTorch, torchaudio, CUDA, FFmpeg, ONNX Runtime, ASR model or unused provider plotting/audio framework was installed. Existing core/API/test pins remain. `audioop` and Starlette/AnyIO deprecation warnings are genuine remaining compatibility limits, not suppressed failures. Python 3.12 is untested; 3.13+ unsupported by this prototype.

Linux provider wheel hashes/member paths were inspected with two 128-KiB range fetches; actual Linux setup/inference remains pending. Offline provisioning accepts an already-local pinned wheel. Native hashes are verified at load with a bounded stat-keyed verification cache. Custom explicit paths retain compatibility but require independent identity/delay/license acceptance.

Dependency cleanliness does not resolve model-weight rights. Current RNNoise commercial adoption/redistribution remains blocked by the separate licensing/provenance uncertainty; no uncertain binary was committed or bundled. No global installation, system configuration, administrator operation or remote publication occurred.
