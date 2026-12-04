# Run B checkpoint acceptance and development evaluation

December 4, 2026. This procedure prepares the existing public API for Claverfred's
checkpoint. Run B and its ONNX export have not been supplied or executed here.
Claverfred owns training/export. The five QI final clips remain untouched.

## 1. Receive an immutable experimental bundle

Obtain the actual trained Run B checkpoint, configuration, supplier revision,
code/data/weight rights declaration and sequential CPU vectors through the team's
approved process. Place it in a **new** `models/experiments/<supplier-version>`
directory. Preserve original `models/ft_v1` and existing experiments. Do not change
Claverfred's branch, relabel config-only old-weight LA0 as Run B, or edit lookahead
to make a latency figure pass.

The supported DF3 bundle contains `config.ini`, its declared checkpoint, and
`streaming-model.json` as documented in `STATEFUL_STREAMING_GUIDE.md`. Record
actual SHA256 values; placeholders must not be treated as approval. The loader
checks contained paths, bounded files, CPU restricted tensor loading and a full
strict state dictionary. A compatible zero-lookahead checkpoint uses the same
`deepfilter_ft_v1_streaming` API and `model_path` parameter. Unsupported topology
must fail explicitly and needs a separately verified adapter.

## 2. Run integration preflight without official audio

Use the existing isolated Python 3.11 CPU runtime and approved local assets:

```powershell
$py = 'work/model-optimization/venv/Scripts/python.exe'
# Replace this placeholder with the received experimental bundle directory.
$bundle = 'models/experiments/<supplier-version>'
& $py scripts/accept_streaming_checkpoint.py --model-directory $bundle --output work/run-b-integration-preflight.json
```

This performs actual strict checkpoint loading, unmodified batch-versus-stream
native spectral/waveform comparison, EOS checking, and 10 ms PCM processing of
the existing public digit fixture. It verifies original ft_v1 hashes and leaves
`model_accepted=false`. An integration pass is not model-quality, licensing,
latency, business or QI acceptance. The current-config and config-only LA0
interfaces are tested now; actual Run B numerical/performance results remain
pending the real checkpoint.

Require supplier vectors with at least eight consecutive native input frames,
expected outputs, EOS/reset behavior, a nonzero recurrent state, exact model and
config hashes, frame/window/lookahead definitions and stated float tolerances.
Use synthetic or appropriately licensed development excitation. Keep any vectors
containing real speech outside Git. Compare sequential outputs and reset
reproducibility before adopting a future runtime. The native batch oracle tests
our adapter; it does not replace the supplier's independent vector evidence.

## 3. Benchmark the same bundle through both implementations

```powershell
& $py scripts/benchmark_cpu_pair.py --model-directory $bundle --label run_b_cpu
& $py -m pytest tests tests_rescue tests_optimization -q
```

Both sides of the paired benchmark load **that same bundle**: immutable
`8a050c1` streaming code versus the current code. Inputs, model/config, CPU core,
thread count and 10 ms calls remain identical. Report every full-stream,
controlled and paced repeat, service/capture percentiles and maxima, exact
length, fallback, initialization and 60-second stability. Throughput includes
stream processing and flush, with initialization excluded and reported
separately. Do not substitute native-frame or batched-file throughput. A trained
Run B versus ft_v1 quality comparison is a separate development experiment.

Original ft_v1 retains supplier-reported 40 ms algorithmic latency and its
existing alignment metadata. A future bundle's timing derives from its actual
configuration and measured output availability, not a renamed latency field.
Strict under-30-ms and at-least-5× requirements stay in force pending Wilson's
clarification of production scope.

## 4. Freeze the authorized sim_v1/dev subset

The local path is not yet available. Do not guess it, search private final-test
folders or download a corpus. Once the owner provides the actual local path,
verify dataset provenance, permission, speaker/noise separation, complete
utterances and real reference transcripts. The supplier simulator writes
`dev/noisy/<id>.wav`, `dev/clean/<id>.wav` and `dev/meta.csv`; full-utterance dev
preserves its source transcript. Empty/truncated references are rejected.

```powershell
# Operator must supply the actual existing local source and ASR directories.
$dev = '<provided-local-path>/sim_v1/dev'
$asr = '<existing-approved-local-CTranslate2-ASR-directory>'
& $py scripts/evaluate_streaming_development.py --manifest data/local_development/sim_v1_dev/frozen-v1.json --prepare-data-root $dev --model-directory $bundle --asr-directory $asr --transcripts-verified --limit 8
```

Start with eight deterministic IDs to verify runtime and data quality. Increasing
the bound is a deliberate owner action; it never triggers downloads. Preparation
freezes clean/noisy audio hashes, references/languages, checkpoint/config hashes,
pipeline settings and four ASR artifact hashes. It refuses to overwrite an
existing frozen manifest. Store transcripts/manifests in ignored private local
development storage. Keep consent documents and identities separately.

## 5. Measure actual streaming-path WER and clean safety

```powershell
& $py scripts/evaluate_streaming_development.py --manifest data/local_development/sim_v1_dev/frozen-v1.json --output work/sim-v1-dev-streaming-aggregate.json
```

Each clean/noisy utterance gets its own real streaming session. Audio passes in
80-sample PCM chunks and is flushed once; it is never independently enhanced
per chunk or processed again as a growing prefix. Both raw and enhanced audio
use identical offline CPU ASR settings: one worker/thread, int8, beam 5, no VAD,
no previous-text conditioning and the pinned default temperature fallback.
Swahili/English language settings are fixed; mixed speech uses the same auto
setting on both sides. The CLI will only load existing hash-verified local
artifacts. No remote recognition or implicit model download is available.

The aggregate report includes uncapped corpus WER counts, raw/enhanced WER and
relative improvement separately for Swahili, English, mixed and combined;
clean-WER increase and the unchanged ≤1 pp safety check; exact format/length;
clipping; and full-stream service separate from ASR/model initialization.
Missing languages remain explicit. Raw WER zero gives undefined relative gain,
not a passing improvement. No reference, hypothesis, clip ID or private path is
exported. Annotated business-detail accuracy and independent listening remain
separate pending evidence; token recall is not substituted.

The included automated scoring tests use synthetic labels, not recognition
quality evidence. A real local-ASR public-digit streaming smoke is diagnostic
only. Neither substitutes for representative sim_v1/dev and code-switching
evaluation. Do not tune on the earlier tiny FLEURS heldout observations.

## 6. Freeze selection before the single QI evaluation

Wilson must confirm Quantum's production ASR, raw-versus-original-DF3 baseline
and whether 30 ms covers the model or complete pipeline. Preserve the existing
20% relative WER reduction, ≤1 pp clean degradation, 15 pp annotated detail gain,
strict <30 ms and ≥5× requirements; report alternative comparisons separately.

Only after development selection and owner review, freeze code commit,
checkpoint/config hashes, preprocessing/wet settings, ASR artifacts/settings,
data membership, language policy, normalization and all benchmark evidence.
Record supplier rights and speech review. Evaluate the final selected candidate
on the five locked QI clips **once** on authorized infrastructure. The new
development CLI has no official-evaluation mode and must not be used to bypass
that boundary. No QI evaluation has been run by this optimization pass.
