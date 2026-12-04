## Current update — December 4, 2026

Genuine unchanged-ft_v1 CPU streaming is now implemented as `deepfilter_ft_v1_streaming` in the isolated runtime. All 145 tests passed. Full stream throughput is 2.603×; dedicated controlled/paced maxima are 47.360/52.945 ms, with a separate 62.772 ms benchmark outlier. Under 30 ms and 5× full-stream targets remain unmet. RNNoise remains the default. Eight bounded FLEURS clips and local CPU ASR were obtained with approval; preliminary diagnostics do not establish representative acceptance. No final QI clip was accessed. Model/ASR binaries and downloaded recordings are excluded from Git/delivery. See the [current integration guide](../../docs/STATEFUL_STREAMING_GUIDE.md) and its linked dated reports. Earlier phase claims below are historical, including older no-supplier/no-ASR statements and latency successes.

<!-- CURRENT_STATEFUL_UPDATE_END -->

# Supplier integration for Claverfred

The actual fine-tuned model has **not** been supplied. Existing ONNX contract tests use injected runtimes; they do not establish real ONNX inference. The acceptance interface is ready in `evaluation/model_acceptance.py` and `scripts/accept_model.py`. No training, model export or teammate work was performed on Claverfred's behalf.

Supported production interface: self-contained waveform ONNX, CPUExecutionProvider, float32 tensors, static dimensions, native 8/16/48 kHz, one frame in/out, optional explicit recurrent state. Dynamic axes, external tensor data, multiple ONNX graphs, feature/spectral models, CUDA/custom operators and implicit remote assets are not supported by this adapter. Put the ONNX file and [example manifest](../../models/custom.example.json) together under ignored `models/`; replace every placeholder and calculate the actual SHA 256. Do not commit private weights.

Manifest names/version/paths/tensor identifiers are bounded; model file<=100 MB, manifest<=64 KiB, rank 1..4 positive dimensions, frame/delay<=1 s and aligned to integral 8 kHz samples, <=16 recurrent states and <=1,000,000 state floats. Frame input/output shape products must equal native frame size. States have distinct input/output names and static shapes. Runtime metadata must agree exactly on names, shapes and `tensor(float)`; every inference validates finite output/state dtype/shape before atomically updating state. Call `reset()` for a new caller; never share a session's state between calls. Output duration after fixed delay alignment/flush must match input exactly.

Input is normalized mono float32 waveform; telephone ingress is little-endian PCM16 at 8 kHz, converted internally. Declare architectural waveform delay in native samples, including analysis/synthesis windows, feature accumulation and lookahead. Do not put Python processing time in this field. Supply a causal impulse or broadband alignment vector as well as genuine licensed speech; correlation verification requires usable excitation. The pipeline aligns the dry branch to this declared delay. Incorrect delay creates artifacts and invalidates latency claims.

## Concrete latency budget

Verified current chain: native 20 ms + two FIR legs 2.5 ms + frame/caller accumulation up to 10 ms =32.5 ms structural, before execution. Final controlled 10 ms maximum 35.673 ms; the actual paced maximum 46.097 ms includes scheduling. Reducing Python time or fine-tuning the same weights does not remove its architectural delay.

For an 8 kHz native model with <=5 ms frame/caller chunks, target declared model delay<=15 ms: 15+5+0=20 ms structural, leaving<10 ms for actual compute/scheduling. For a 16 kHz model using current 8↔16 kHz filters, budget the same 2.5 ms combined group delay: 15+5+2.5=22.5 ms, leaving<7.5 ms. These are **design budgets, not measured guarantees**. Require actual controlled 2.5/5/10/20 ms runs and paced deployment-size runs on the target server. With a 10 ms model frame, declared delay must be materially below 17.5 ms to leave compute/scheduling room. The benchmark's observed scheduler variation must be addressed on the actual server; no native model alone guarantees an operating-system deadline.

Historical official RNNoise v 0.1 source suggests one less 10 ms waveform hop than the current delayed-spectrum architecture, but no approved compatible binary/weight rights were verified. DTLN's 16 kHz analysis 512/hop 128 pipeline needs a spectral two-stage adapter and has 32 ms context; its hop is not total latency. GTCRN similarly requires a dedicated spectral/window/state interface. None was adopted. See [final investigation](../../reports/final/LATENCY_AND_LICENSING.md).

## Supplier delivery and acceptance

Provide immutable artifact/version, upstream/export commit, native sample rate, full tensor/state manifest, frame/lookahead/window/total delay derivation, code and **weight** licenses, training-data rights/provenance, commercial/redistribution declaration, CPU dependency versions and at least two sequential input/output test-vector frames with nonzero recurrent state. Include tolerances, SHA 256 of artifact and licensed speech fixtures, clean/soft/mixed-language examples, reference transcripts and independent listening notes. Do not supply Quantum's official evaluation clips for development.

Templates: [license declaration](license-declaration.example.json), [vectors](vectors.example.json), [speech review](speech-review.example.json), [manifest](../../models/custom.example.json). They are placeholders and intentionally cannot pass acceptance unchanged. Supplier declaration validation is not legal verification; Wilson must examine the referenced evidence. The finite acceptance flag additionally requires `startup_approved: true`, set only after the startup independently reviews those artifact-specific rights.

```powershell
.\.venv\Scripts\python.exe scripts/accept_model.py --manifest models/supplier/manifest.json --license models/supplier/license.json --vectors models/supplier/vectors.json --output work/model-preflight.json --preflight
.\.venv\Scripts\python.exe scripts/accept_model.py --manifest models/supplier/manifest.json --license models/supplier/license.json --vectors models/supplier/vectors.json --speech data/local_development/short.wav --speech-review data/local_development/review.json --output work/model-acceptance.json
```

Preflight verifies hashes/manifest/declaration/vector dimensions; it does not parse or execute the graph. Full acceptance checks actual CPU runtime metadata, sequential outputs against supplier vectors, reset reproducibility, bounded fixture duration, exact output count, finite samples, fallback absence, one-core affinity, finite file>=5 x, controlled and paced live latency, sampled RSS<=512 MB and matching human speech-review hashes. <=10 ms live caller runs must each be<30 ms for its finite acceptance flag; 20 ms caller results are reported separately. The runtime artifact/state limits do not sandbox an untrusted native model or impose a hard OS memory/time limit. Review trusted supplier assets before execution. A single fixture acceptance is not multilingual or official acceptance.

For feature inputs implement a new adapter: causal analysis window/hop, normalization/feature layout, complex phase handling, synthesis overlap-add, recurrent caches, dry-path alignment, declared full delay, flush/reset, resource caps and golden vectors. Do not disguise spectra as waveform frames or assume its lookahead from exported tensor shape.

Integration example:

```python
from audio_pipeline import AudioPipeline, PipelineConfig
pipeline = AudioPipeline(PipelineConfig(model='onnx', model_path='models/supplier/manifest.json', fail_safe=False, max_chunk_samples=40))
with pipeline.create_session() as session:
    # Each chunk is mono8kHz little-endian PCM16; <=40 samples for this example.
    output_pcm = session.process(input_pcm_chunk)
    final_pcm = session.flush()
```

Stage any approved replacement under a new version directory; never overwrite the known baseline asset/manifest. Preserve configuration and acceptance report hashes. Validate offline Python/CLI integration before exposing a new choice to the frontend (the current HTTP enum deliberately omits ONNX paths). Rollback selects `rnnoise` and its existing asset hash; do not bypass unresolved commercial weight rights. Claverfred owns model/training/export; Gloria owns adapter validation; Wilson owns adoption/licensing.
## Latency rescue update — 2026-11-28

The explicit legacy RNNoise profile is implemented and verified with actual stateful native inference. It remains a development option and does not replace Claverfred's pending supplier model. See the [source hash manifest](legacy-source-manifest.json) and [portable build/offline provisioning](../../docs/LEGACY_RNNOISE_BUILD.md).

New DPDF/Call spectral adapters are comparisons rather than automatic waveform interface conversions. The actual supplier artifact, declared sampling/state/delay vectors, license provenance and word preservation review remain required. Existing intake manifests and the evaluation boundary are unchanged. [Current comparison](../../reports/NEURAL_CANDIDATE_COMPARISON.md).
