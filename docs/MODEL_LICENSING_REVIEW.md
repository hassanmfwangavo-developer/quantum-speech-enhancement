# Model and audio licensing review

Review scope: authoritative upstream materials inspected during Phase 2, plus hashes of actually used assets. No uncertain neural asset is included in Git, the source ZIP or the Git bundle. Extraction into ignored local storage is not a grant of commercial or redistribution rights.

| Resource | Evidence and distinction | Commercial use / redistribution status |
|---|---|---|
| RNNoise source | [Official COPYING](https://github.com/xiph/rnnoise/blob/main/COPYING) covers the library code under BSD-3-Clause | Code permission is permissive, subject to license conditions/notices; it does not alone answer weight rights |
| Native binary provider | [pyrnnoise maintainer repository](https://github.com/pengzhendong/pyrnnoise), [pinned 0.4.6 wheel](https://pypi.org/project/pyrnnoise/0.4.6/), Apache-2.0 packaging metadata | Packaging/source terms must be distinguished from incorporated RNNoise code and trained weights |
| Specific RNNoise embedded weights | Used DLL SHA256 `2ed431c1e2924d7f8c0e2b785d8f3a55a84b9cdda649b0e7a82392636244ec1d`; model weights reside inside it. [Upstream issue 284](https://github.com/xiph/rnnoise/issues/284) requests an explicit weight-license statement; no maintainer clarification was present in inspected material | **Unclear: startup adoption and commercial redistribution blocker.** Do not infer rights from the library or wrapper license |
| DeepFilterNet3 code/weights | [Official license statement](https://github.com/Rikorose/DeepFilterNet#license) explicitly includes both code and weights, MIT or Apache-2.0 | Upstream states permissive rights under the chosen license conditions; retain required notices and review bundled runtime dependencies before redistribution |
| FSDD public development speech | [Pinned v1.0.10 README](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/v1.0.10), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | Commercial reuse is allowed under attribution, modification marking and share-alike conditions |
| Concatenated/noisy/enhanced FSDD derivatives | Source attribution and transformations in `samples/manifest.json` | Retain CC BY-SA 4.0 for distributed audio derivatives; those terms do not automatically license original application code |
| FLEURS candidate speech | [Publisher dataset card](https://huggingface.co/datasets/google/fleurs) states CC BY 4.0 | No new audio was incorporated; individual sample retrieval failed, so no derivative or new evaluation result exists |

The actual Windows provider wheel is pinned by SHA256 `f34c07815581e110a84e820e7abf452578ad6d2d8af4b4178e2541d247e2d634`; native hash and provider origin are stored in ignored `models/rnnoise/runtime.json` and the public hash-only reproduction report. The provider repository's inspected source submodule points at `70f1d256acd4b34a572f999a05c87bf00b67730d`; its current source/model-version files are not an attestation proving which weight tarball produced the distributed DLL. The binary itself is pinned; exact trained-weight provenance/rights remain unverified.

DeepFilterNet's official Windows executable hash remains `75e11fa16445f560cb6b021521ddb89e89270d13b83089705d98776f58fd7915`. It is the presently verified alternative with an explicit upstream code-and-weight statement, but this project's adapter is file-only and does not solve live sub-30-ms acceptance.

## Lower-latency investigation

* [RNNoise v0.1 source](https://github.com/xiph/rnnoise/blob/v0.1/src/denoise.c) synthesizes the current `X` rather than the newer `delayed_X`. The source suggests one less 10-ms hop of waveform lag, but no compatible legacy Windows binary was verified here, no compiler was available on PATH, and model-weight commercial rights were not established. No unverified legacy binary was adopted or distributed.
* [GTCRN official inference code](https://github.com/Xiaobin-Rong/gtcrn/blob/main/infer.py) uses 16 kHz, a 512-sample analysis window and 256-sample hop. [Its streaming documentation](https://github.com/Xiaobin-Rong/gtcrn/tree/main/stream) describes CPU ONNX deployment. That front end does not establish a sub-30-ms complete telephone pipeline. Windows execution, complete streaming delay, checkpoint-specific rights and representative preservation were not verified; no extra framework/checkpoint was installed.
* Current RNNoise retains actual working stateful CPU inference; DeepFilterNet retains actual file inference. A lower-latency candidate requires an explicitly licensed artifact, compatible native/CPU runtime, known delay/state contract and the same causal/quality tests before replacement. Faster frame computation cannot remove model lookahead.

The team should obtain a model-specific rights/provenance statement from the relevant owner before adoption, or choose an artifact with an explicit compatible weight license. No external message, issue comment, source/model upload or remote Git action was performed. Project source-license selection remains Quantum/project-owner work.


## Final Phase 3 handoff

Current implementation/evidence supersedes historical counts/timings above: [final implementation](../FINAL_IMPLEMENTATION_REPORT.md), [acceptance](../reports/FINAL_ACCEPTANCE_REPORT.md), [benchmark](../reports/FINAL_BENCHMARK_REPORT.md), [team handoff](../handoff/README.md). Final suite 106 passed,0 failures/errors/skips; actual HTTP and both neural engines verified. Strict 30 ms not achieved; representative/official WER, actual supplier model/ASR and Linux execution pending. RNNoiseweight rights remain unresolved. [Final investigation](../reports/final/LATENCY_AND_LICENSING.md) and [dependency/security review](../reports/final/SECURITY_AND_DEPENDENCIES.md) record current primary-source checks, patchedAPIdependencies and exact limitations. Use the new handoff paired evaluator for JSON/CSV/Markdown; the legacy JSON-list evaluator remains compatible.
