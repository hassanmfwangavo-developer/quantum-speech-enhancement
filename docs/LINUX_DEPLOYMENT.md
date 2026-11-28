# Linux CPU deployment — execution pending

No authorized accessible Linux runtime was available. Read-only WSL inventory returned `Wsl/E_ACCESSDENIED`; no WSL, Docker, VM, compiler or system package was installed. Windows verification is not Linux verification. Archive member names of both pinned Linux native-provider wheels were inspected with 128-KiB range reads; that validates packaging paths only, not inference or ABI support.

On an existing authorized Linux machine, use a normal user and Python 3.11:

```sh
sh scripts/setup.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
.venv/bin/python -m pip check
.venv/bin/python cli.py models
.venv/bin/python scripts/fetch_deepfilter.py  # explicit optional official x86_64 CPU file engine
.venv/bin/python -m pytest --junitxml=reports/phase2/linux-tests.xml
.venv/bin/python cli.py enhance --input samples/development_noisy.wav --output outputs/enhanced.wav --model rnnoise
.venv/bin/python cli.py benchmark --input samples/development_noisy.wav --model rnnoise --report reports/phase2/linux_benchmark
sh scripts/run.sh
```

`setup.sh` creates/reuses `.venv`, installs the verified dependency declarations, downloads/extracts only a pinned ~13.3 MB RNNoise native-provider wheel if no asset exists, installs this project editably, verifies inference and runs `pip check`. The frontend provider distribution is not installed. Linux x86_64/aarch64 platform assets have distinct hashes in `audio_pipeline/native_assets.py`; exact native hashes are computed after verified extraction. Cross-platform package compatibility, CPU instructions and actual server performance remain pending. Other architectures require their own verified provisioner, not a guessed binary.

For offline provisioning, obtain matching CPython 3.11 Linux wheels on an approved connected machine using `pip download --only-binary=:all: -r requirements-verified.txt`. Separately obtain the pinned provider wheel **without installing it**, then run `scripts/provision_rnnoise.py --wheel <LOCAL_PLATFORM_WHEEL>`. Install dependencies with `--no-index --find-links=<WHEELHOUSE>`, then this source with `--no-deps --no-build-isolation`. Provision the optional official DeepFilterNet Linux executable separately and record its hash. A Windows wheelhouse/DLL does not install or run as a Linux asset.

The native provisioner keeps binary/manifest under ignored `models/rnnoise/`; inference reads only local assets. `QUANTUM_RNNOISE_LIBRARY` and `QUANTUM_DEEPFILTER_BINARY` permit explicit approved local paths. Custom binaries require their own delay, identity and licensing verification. RNNoise model-weight rights remain unresolved; do not deploy commercially or redistribute uncertain weights without owner clarification. DeepFilterNet upstream explicitly licenses code and weights, but this adapter is file-only.

Integrate before existing ASR with `clean_audio()` or one `pipeline.create_session()` per caller. Feed ordered PCM16 mono 8 kHz chunks, forward all returned bytes plus `flush()` tail, and close on cancellation. File duration and stream lifetime are separate; configure `stream_max_seconds` if the backend needs a caller lifetime policy. Preserve backpressure and the native model state, not per-chunk reinitialization.

The local API has bounded request admission, processing deadlines and result storage; it still requires separate production authentication, resource/load acceptance and authorized deployment. Run aggregate private evaluation only on Quantum infrastructure, using the untouched official set after configuration freeze. Share only approved aggregate results. No production deployment or adoption is claimed.


## Final Phase 3 handoff

Current implementation/evidence supersedes historical counts/timings above: [final implementation](../FINAL_IMPLEMENTATION_REPORT.md), [acceptance](../reports/FINAL_ACCEPTANCE_REPORT.md), [benchmark](../reports/FINAL_BENCHMARK_REPORT.md), [team handoff](../handoff/README.md). Final suite 106 passed,0 failures/errors/skips; actual HTTP and both neural engines verified. Strict 30 ms not achieved; representative/official WER, actual supplier model/ASR and Linux execution pending. RNNoiseweight rights remain unresolved. [Final investigation](../reports/final/LATENCY_AND_LICENSING.md) and [dependency/security review](../reports/final/SECURITY_AND_DEPENDENCIES.md) record current primary-source checks, patchedAPIdependencies and exact limitations. Use the new handoff paired evaluator for JSON/CSV/Markdown; the legacy JSON-list evaluator remains compatible.
## Latency rescue update — 2026-11-28

The legacy rescue artifact is verified only on Windows AMD64; its adapter refuses other platforms. Existing Linux baseline/supplier deployment instructions remain, but actual Linux execution and legacy build provenance are pending. Do not transfer the Windows DLL or relax its hash check on Linux. Independent Linux build/asset verification, source/weight rights review, full tests and paced causal benchmarks are required before Linux legacy acceptance. [Current report](../reports/LATENCY_RESCUE_REPORT.md).
