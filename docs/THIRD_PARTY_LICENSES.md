## Current update — December 4, 2026

Genuine unchanged-ft_v1 CPU streaming is now implemented as `deepfilter_ft_v1_streaming` in the isolated runtime. All 145 tests passed. Full stream throughput is 2.603×; dedicated controlled/paced maxima are 47.360/52.945 ms, with a separate 62.772 ms benchmark outlier. Under 30 ms and 5× full-stream targets remain unmet. RNNoise remains the default. Eight bounded FLEURS clips and local CPU ASR were obtained with approval; preliminary diagnostics do not establish representative acceptance. No final QI clip was accessed. Model/ASR binaries and downloaded recordings are excluded from Git/delivery. See the [current integration guide](STATEFUL_STREAMING_GUIDE.md) and its linked dated reports. Earlier phase claims below are historical, including older no-supplier/no-ASR statements and latency successes.

<!-- CURRENT_STATEFUL_UPDATE_END -->

# Third-party licenses and current provisioning

The original collected dependency notices remain under `docs/licenses/`; original metadata remains in `reports/dependencies.json`. The current installed package/version/dependency inventory and clean `pip check` result are in `reports/phase2/dependency_verification.json`. NumPy/SciPy include bundled third-party notices; retain them when deploying their binary wheels. Package metadata is not a substitute for those notices.

RNNoise library code is BSD-3-Clause; pyrnnoise provider packaging is Apache-2.0. The provider distribution itself has been removed from the dedicated environment after migration; only the hash-pinned native asset remains in ignored local storage. Its embedded model-weight rights are a separate unresolved adoption/redistribution blocker. No binary or weights are bundled. See `MODEL_LICENSING_REVIEW.md` for primary links, exact hashes, code/weight distinction and inspected provenance limits.

DeepFilterNet upstream explicitly dual-licenses code and weights MIT/Apache-2.0. The official executable is obtained separately; deployment must retain applicable notices for it and its runtime dependencies. FSDD source speech/modified audio derivatives are CC BY-SA 4.0, attributed to Free Spoken Digit Dataset v1.0.10, Jackson, Jakobovski and contributors. See the original and Phase 2 sample manifests. Invented recording prompts are not authentic source recordings or reference transcripts.

No ONNX/ASR model was obtained and no future teammate artifact is assigned a license on its owner's behalf. Project application source licensing remains the project owner's decision. This delivery does not grant rights to private customer data or unresolved pretrained weights.


## Final Phase 3 handoff

Current implementation/evidence supersedes historical counts/timings above: [final implementation](../FINAL_IMPLEMENTATION_REPORT.md), [acceptance](../reports/FINAL_ACCEPTANCE_REPORT.md), [benchmark](../reports/FINAL_BENCHMARK_REPORT.md), [team handoff](../handoff/README.md). Final suite 106 passed,0 failures/errors/skips; actual HTTP and both neural engines verified. Strict 30 ms not achieved; representative/official WER, actual supplier model/ASR and Linux execution pending. RNNoiseweight rights remain unresolved. [Final investigation](../reports/final/LATENCY_AND_LICENSING.md) and [dependency/security review](../reports/final/SECURITY_AND_DEPENDENCIES.md) record current primary-source checks, patchedAPIdependencies and exact limitations. Use the new handoff paired evaluator for JSON/CSV/Markdown; the legacy JSON-list evaluator remains compatible.

## Latency rescue update — 2026-11-28

Actual ONNX comparison models were obtained separately in ignored work; the older statement that none was obtained applies only to its historical phase. New adapter-derived source retains DPDFNetApache2 and CallV4MIT notices in`licenses/DPDFNet_LICENSE` and`licenses/Call_Denoiser_V4_LICENSE`. HistoricalRNNoiseBSD notice is`licenses/RNNoise_LEGACY_COPYING`; approved Zig compiler-runtime assembly helper uses`licenses/Zig_COMPILER_RUNTIME_LICENSE` (MIT). No upstream weight Carray, ONNX/native artifact/compiler/venv is redistributed. ORT1.32.0 CPU and flatbuffers/protobuf were installed only in the isolated comparison environment; distribution must retain their applicable wheel notices. Public legacy preview is an FSDDCCBYSA4 derivative, attributed in`samples/latency_rescue_manifest.json`. See [model comparison](../reports/NEURAL_CANDIDATE_COMPARISON.md) for exact versions/hashes/weight rights caveats.
