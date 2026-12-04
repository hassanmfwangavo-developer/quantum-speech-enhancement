# Focused streaming CPU performance pass — December 4, 2026

## Outcome and retained change

Retained only the batched-matrix grouped-convolution kernel in `audio_pipeline/denoisers/deepfilter_stream.py`. It expresses the same float32 convolution using unchanged parameters, without a separate broadcast-product/reduction or einsum dispatch. All other model, buffer, recurrent-state, resampling, lookahead, session and latency logic remains byte-equivalent to `8a050c1`. Original ft_v1 checkpoint/configuration are unchanged, all 25 starting commits are preserved, and all 145 original test cases remain present and passing. No dependency, system installation, GPU training, ONNX export, remote push or official-QI access occurred.

The final predeclared longer confirmation measured **2.249× → 2.361×**, **4.99% geometric paired gain**, with all three pairs improving. It used a continuous 10.7625-second stream (four repetitions of the public fixture), still 80 samples / 160 PCM16 bytes per caller. This is full end-to-end session processing plus flush; model initialization, ASR and post-run statistics are excluded and separately recorded. **5× remains unmet.** The historical 2.603× result is retained as historical evidence, not treated as a same-conditions baseline for today's numbers.

Short-fixture results were mixed and sometimes reversed the apparent gain. The selected kernel's short validation averaged 2.402× before versus 2.328× after. Those unfavorable observations are retained. This is a modest context-dependent optimization, not an unconditional speed or latency guarantee. The focused pass stops here; no favorable subset replaces the full record.

## Paired methodology and every selected-version throughput repeat

Same process, Windows Python 3.11.9, PyTorch 2.7.1+cpu, one verified logical CPU (core 0), one intra/inter-op thread, OMP/OpenBLAS/MKL/Rayon thread environment 1, identical PCM/model/configuration and alternating before/after order. The before implementation is extracted directly from immutable `8a050c12a44ac591623ee0e395109407ef1fa6b4` into ignored storage, without switching branches or resetting the checkout. Warm complete streams are excluded from measurements. Background operating-system load and CPU frequency are not controlled; no power/registry/timer settings were changed. Longer confirmation was chosen and its ≥3%/three-positive-pairs criterion declared before observing that result.

| Fixture / repeat | Order | Before full stream × | After full stream × | Paired speedup × | PCM difference |
|---|---|---:|---:|---:|---:|
| 2.691 s / 1 | before → after | 2.669 | 2.770 | 1.038 | 0 |
| 2.691 s / 2 | after → before | 2.087 | 2.334 | 1.118 | 0 |
| 2.691 s / 3 | before → after | 2.530 | 2.004 | 0.792 | 0 |
| 10.763 s / 1 | before → after | 2.268 | 2.387 | 1.052 | 0 |
| 10.763 s / 2 | after → before | 2.304 | 2.382 | 1.034 | 0 |
| 10.763 s / 3 | before → after | 2.178 | 2.316 | 1.064 | 0 |


All full-stream output pairs above were byte-identical PCM16. Per-call service distributions, initialization, CPU affinity, exact input hashes and complete metadata are in the paired JSON files. No native-frame or batched whole-file rate is substituted for these full-stream numbers.

## Before/after component profiling

| Component | Before µs / caller | After µs / caller |
|---|---:|---:|
| resampling | 288.746 | 243.425 |
| preprocessing | 170.748 | 157.701 |
| stft | 41.118 | 36.359 |
| feature_normalization | 121.958 | 83.398 |
| grouped_convolution | 1748.985 | 1554.496 |
| recurrent | 1982.382 | 1833.653 |
| mask | 92.062 | 80.230 |
| deep_filter_and_mix | 191.495 | 162.761 |
| synthesis | 79.308 | 57.102 |
| other_neural_graph | 2491.206 | 2167.475 |
| spectral_python_and_tensor_preparation | 348.203 | 321.873 |
| other_python_pipeline_and_output | 435.000 | 389.157 |


These are **instrumented diagnostic microseconds per 10 ms caller**, baseline then candidate in the same process, with identical input/settings and C++ profiler scopes retained inside the actual one-frame TorchScript graph. Twenty warmup calls and EOS are excluded; 250 caller calls contain 249 native/neural frames due to the partial final chunk. Scope instrumentation, additional operator events and compiler barriers affect cost, so these timings identify work and are not latency/throughput acceptance evidence. Residual Python rows include tensor preparation, validation, copies, mixing, output handling and instrumentation, not pure interpreter instruction time. Parent neural/spectral totals are stored separately and must not be added again to this non-overlapping table.

The dominant remaining costs are recurrent matrix operations, grouped convolution, and other neural operators such as dense convolution/grouped linear/activation execution. STFT, normalization, synthesis and resampling are smaller. Operator counts/self-times are included without truncation in `paired_before_profile.json` and `paired_after_profile.json`. Full-stream uninstrumented comparisons decide retention; changes in unchanged component timings must not be attributed to an invented algorithmic improvement.

## Allocation investigation and rejected changes

The original implementation stacks five complex spectra (19,240 bytes) for each neural call, creates temporary feature tensors and a state tuple, and copies spectra/output for ownership. A prototype tested a mirrored fixed ring, cached tensor views, cached explicit state tuples, `astype(copy=False)`, removal of an unused target copy, and elimination of redundant analysis/synthesis/output copies. Its 38,480-byte mirror traded fixed storage for fewer per-frame allocations and passed correctness tests.

However, the isolated buffer ablation regressed by about 2.4% geometrically under the same new matrix kernel. It was removed. Original copying, chronological deque history and state handling are preserved; output ownership has an additional real-model regression test. No temporal-cache aliasing, manual GRU rewrite, reduced precision, quantization or extra compilation dependency was introduced. Existing TorchScript freezing/constant folding remains. The retained kernel uses the original trained float32 parameters directly.

| Recorded trial | Before × | After × | Geometric change % | Interpretation |
|---|---:|---:|---:|---|
| Original→buffer trial | 1.776 | 1.944 | 9.123 | Diagnostic trial; not final acceptance |
| Original→combined trial | 2.334 | 2.575 | 10.454 | Diagnostic trial; not final acceptance |
| Combined full validation | 2.658 | 2.851 | 7.228 | Diagnostic trial; not final acceptance |
| Kernel ablation, cleanup failure | 2.230 | 2.450 | 8.837 | Harness cleanup failed; successful rerun retained |
| Kernel isolated with common new buffers | 2.702 | 2.900 | 7.347 | Diagnostic trial; not final acceptance |
| Buffers isolated with common new kernel | 2.964 | 2.890 | -2.386 | Buffer trial rejected |
| Selected kernel, short validation | 2.402 | 2.328 | -2.772 | Mixed short result retained in evidence |
| Selected kernel, final longer confirmation | 2.249 | 2.361 | 4.989 | Retained criterion passed |


Rejected source is preserved as `rejected_buffer_candidate.py.txt`; it is evidence, never imported by the production pipeline. All diagnostic JSON and complete pair CSV remain available. An early kernel-ablation run finished measurements but failed affinity restoration because a local variable was shadowed; the harness was fixed and the successful verified rerun is reported. Its initial data are retained under `kernel_ablation_cleanup_error.json` rather than silently treated as a clean run.

## Causal latency: every selected-version repeat

| Version | Clock | Repeat | P50 ms | P95 ms | P99 ms | Max ms |
|---|---|---:|---:|---:|---:|---:|
| before | Controlled | 1 | 42.210 | 53.840 | 69.012 | 74.999 |
| after | Controlled | 1 | 41.948 | 46.507 | 47.351 | 49.676 |
| before | Controlled | 2 | 41.111 | 45.621 | 46.168 | 47.328 |
| after | Controlled | 2 | 41.118 | 45.629 | 46.235 | 47.484 |
| before | Controlled | 3 | 41.129 | 45.634 | 46.216 | 47.048 |
| after | Controlled | 3 | 41.089 | 45.594 | 46.158 | 47.191 |
| before | Paced | 1 | 41.904 | 46.412 | 47.115 | 51.615 |
| after | Paced | 1 | 42.406 | 54.625 | 76.028 | 84.855 |
| before | Paced | 2 | 42.967 | 48.837 | 57.596 | 65.828 |
| after | Paced | 2 | 42.040 | 46.611 | 47.921 | 53.426 |
| before | Paced | 3 | 42.643 | 47.424 | 50.217 | 55.622 |
| after | Paced | 3 | 42.712 | 47.645 | 50.515 | 59.236 |


Candidate observed maxima: **49.676 ms controlled / 84.855 ms paced**. All alignments verified, no fallback occurred, and before/after latency metadata are identical. Scheduler excursions remain visible. The prior 62.772 ms outlier and original 47.360/52.945 ms dedicated maxima remain historical; they are not substituted for this pass's worse observations. Complete raw events, service percentiles, first-output timestamps and EOS distributions are in `selected_paired.json`. `all_causal_repeats.csv` additionally includes every before/after causal repeat of the earlier combined candidate.

Supplier algorithmic latency stays **40 ms**. The existing 30 ms waveform alignment plus 2.5 ms FIR group delay and up to 10 ms frame collection gives the unchanged **42.5 ms pre-compute pipeline estimate**. No lookahead or timing field was changed. Strict under 30 ms fails regardless of the modest execution gain. Wilson's model-only versus complete-pipeline interpretation remains pending; no acceptance threshold is redefined.

## Numerical equivalence, memory and stability

Current checkpoint preflight measured native spectral maximum error 6.50781442624e-11 and waveform maximum error **7.45058059692e-09**, below 8e-9. The oracle is the unmodified batch model using the same original weights/configuration, including finite-file padding and EOS. Current LA2 and config-only LA0 passed strict native tests. Config-only LA0 is not trained Run B or quality acceptance.

Each implementation also processed 60 seconds of actual neural streaming. Candidate elapsed time including flush and bounded diagnostics: 24.518 s, 2.447×. It returned exactly 480,000 samples; output SHA256 matched the baseline. Spectral history stayed at five frames; convolution/GRU shapes were unchanged at 100, 1,000, 3,000 and 6,000 frames; timing history stayed bounded. Candidate sampled RSS was [405864448, 405864448, 405864448, 405864448] bytes, flat in these samples. The benchmark process holds both implementations/graphs, so this is not per-model memory, total parent-plus-file-worker memory, OS peak or an indefinite stability guarantee. No thermal sensor claim is made.

## Actual regression, API and development-workflow verification

**155 tests passed, zero failures/errors/skips**, including all 145 original cases, in 53.82 seconds. Ten new cases cover grouped math including dilation/stride, output ownership, strict native equivalence, language/corpus weighting, clean safety, data hash freezing and official-data rejection. Existing session isolation/reset/partial flush, all RNNoise/ONNX/file profiles and FastAPI tests remain passing. Existing test files/assertions and dependency manifests were not modified. Both main and isolated `pip check` passed.

After tightening rejection of official/non-JSON manifest paths before file access, the three development guard/scoring cases were rerun successfully (seven unrelated cases deselected in that focused run); this is separate from the complete 155-case suite.

Actual localhost HTTP/CLI checks passed: readiness, enhancement, metrics, benchmark and byte-identical 8 kHz mono PCM16 output. Fresh captures are under `handoff/frontend/cpu_performance`. File-worker reuse/recovery remains verified separately; its warm rate is not used as streaming performance. Initial regression launches were interrupted because the sandbox blocked Windows asyncio's localhost socket; a localhost-only testing permission resolved the setup issue. No Internet download/upload or remote Git action was performed.

The separate server-internal controlled benchmark reported P50/P95/P99/max 41.969/46.550/47.541/50.461 ms. This is an additional unpaired API verification run, excludes HTTP transport latency, and was not used for optimization selection.

The new development workflow was exercised with real existing local CPU ASR and actual 10 ms streaming on the approved public digits while Python network entrypoints were denied. Literal noisy WER was 0% raw and enhanced, so relative gain is undefined. Literal clean WER was 100% on both sides (three reference words each), giving 0 pp delta; no alternate number normalization replaces those scores. This validates execution/scoring plumbing only. Swahili and mixed speech, representative preservation, annotated details and listening remain pending. No new FLEURS optimization or official-QI use occurred.

## Run B readiness, sim_v1/dev and remaining blockers

`docs/RUN_B_ACCEPTANCE_PROCEDURE.md` supplies immutable bundle intake, strict native and PCM preflight, identical-bundle paired commands and the frozen development evaluation procedure. `scripts/accept_streaming_checkpoint.py` executes actual CPU integration checks while keeping model acceptance false. Existing future-manifest tests prove compatible checkpoint substitution through the same API, but the real trained Run B checkpoint and supplier sequential vectors are unavailable. No GPU training or ONNX export was duplicated.

`scripts/evaluate_streaming_development.py` imports the supplier's actual `sim_v1/dev/meta.csv` only after an explicit local path is supplied, freezes references/languages/audio/model/config/ASR hashes, then scores raw and genuinely streamed clean/noisy audio by language and combined corpus counts. It has no official-evaluation mode. It rejects official declarations/paths, changed files, missing real references and non-10-ms/non-neural/fallback settings. Aggregate output omits transcripts, hypotheses, IDs and private paths.

The local sim_v1/dev path, production ASR/baseline/latency-scope clarification, trained Run B/ONNX artifacts, representative Swahili/mixed/soft speech, business annotations/listening and artifact rights remain blockers. Keep the five final QI clips locked. Freeze development selection and all identities first, then evaluate the final selected candidate on QI once. No final candidate has been selected for QI in this pass.

## Reproduction

```powershell
$py = 'work/model-optimization/venv/Scripts/python.exe'
& $py scripts/profile_streaming_cpu.py --paired --label new_profile
& $py scripts/benchmark_cpu_pair.py --label new_short
& $py scripts/benchmark_cpu_pair.py --screen --fixture-repetitions 4 --label new_confirmation
& $py -m pytest tests tests_rescue tests_optimization -q
& $py scripts/accept_streaming_checkpoint.py --model-directory models/experiments/ft_v1_la2 --output work/new-preflight.json
```

Use unique labels; measurement files are not overwritten. To reproduce rejected-buffer ablations, explicitly pass the trusted frozen source via `--candidate-source reports/streaming_cpu_pass/rejected_buffer_candidate.py.txt`, then `--buffers-only-baseline` or `--original-buffers-baseline` with `--screen`. They never change production source. The paired benchmark extracts the immutable baseline locally; no remote fetch or branch reset is needed. Use the Run B procedure for actual future supplier artifacts and private data. Do not rerun historical report generators over this latest dated update.
