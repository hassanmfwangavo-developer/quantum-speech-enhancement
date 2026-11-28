# Latency rescue report

Review date:2026-11-28. Baseline branch `feature/audio-pipeline`, startingHEAD `7db683a8f9f06ceb1e65132412e3a7925e0bad79`:18 existing local commits and106 original tests. All original tests/assertions, RNNoise and DeepFilter baselines, supplier interface, FastAPI paths and contract1.1 are retained. No remote Git operation, push, paid service, training, GPU, administrator operation or system configuration change was performed.

## Result and selection

**The strict observed30ms target is achieved locally for the explicit `rnnoise_legacy` development profile with10ms callers:23.268ms maximum controlled,26.262ms maximum paced across three repeats each.** Actual persistent neural inference, no fallback, zero residual waveform lag and exact8kHz mono PCM16 duration were verified. File throughput14.862Ãƒâ€” and sustained streaming15.366Ãƒâ€” exceed5Ãƒâ€” on one verified logical CPU. Sampled peak RSS101.324MiB. This is finite local timing acceptance for this profile, not a hard scheduling guarantee, commercial approval, multilingual preservation or Quantum's official acceptance.

Modern `rnnoise` remains `auto`/API/CLI default. Legacy is an explicitly selected development option because noisy SNR is weaker than modern RNNoise, exact embedded-weight commercial rights are unresolved, only Windows AMD64 is verified, and representative conversational/WER evaluation is pending. Call V4 meets timing but severely suppresses quiet speech and is rejected. DPDFNet8k fails latency and full-pipeline throughput. [Full model comparison](NEURAL_CANDIDATE_COMPARISON.md) distinguishes the selected legacy profile from the unchanged default.

At2.5ms legacy callers one paced repeat reached34.907ms; at20ms all paced repeats exceed30ms. Neither is hidden or relabeled. The accepted case is10ms callers with exact settings/asset below. There is no claim that smaller callers always perform better or that the whole product is accepted.

## Fresh baseline and scope

Before modifying implementation:106 tests passed, dependency check clean, native RNNoise inference verified. Fresh same-fixture one-core baseline file9.722Ãƒâ€”, stream9.878Ãƒâ€”; controlled10ms max36.643ms, paced three repeats34.744/35.389/34.941ms, in `latency_rescue/baseline.json` and `baseline-tests.xml`. Older Phase3 results7.562Ãƒâ€”/7.650Ãƒâ€”,35.673ms/46.097ms remain untouched historical evidence.

The formal v2 instrumented comparison records modern RNNoise5.750Ãƒâ€”/5.872Ãƒâ€”,34.475ms controlled/35.735ms paced. Those measurements include different instrumentation, RSS sampling and runtime conditions from the fresh baseline; do not attribute the throughput difference to an implementation speedup or regression. Candidate conclusions use the same formal pipeline/fixture/settings within the new comparison; short runs still have OS/load variation.

21,525samples/2.690625s of licensed public FSDD English digits with synthetic5dB noise. Main Python3.11.9, CPU affinity[0], environment OMP/OPENBLAS/MKL/RAYON threads1; ONNX CPUExecutionProvider only, intra/interop1 and sequential mode. One warmup per engine. Three short controlled and paced repeats at2.5/5/10/20ms; maximum over all repeats is the timing criterion. Model-only service, file/stream throughput, quality and10ms RSS sampling are separate. File includes session initialization; sustained-stream/model-only clock excludes it, with initialization time separately recorded. No prolonged stress test or private/official data was used. No busy wait, GC disabling, global timer change or priority/security policy change.

## Implemented changes

* Added dedicated historical RNNoise ABI adapter with pinned-size/SHA verification before loading, per-session persistent state, reset/close and guarded global FFT-table initialization. A zero warmup followed by complete state reset happens before live-clock start. No modern frame-size getter is assumed; pinned historical header/source establishes480samples. Conservative480sample delay is empirically checked, not a renamed modern lookahead buffer.
* Added exact offline artifact provisioner and a reproducible standalone Clang/LLD build recipe using the approved portable Zig distribution. Source, historical weight-array identity, compiler/archive and output hashes are pinned; arbitrary DLLs are refused. Models are never downloaded at runtime.
* Added `rnnoise_legacy` to configuration, CLI, FastAPI enhance/benchmark and model inventory, preserving existing names/endpoints and contract1.1. Inventory marks it development-only and commercial_approval:false. Explicitly rejected ONNX models are comparison-only, never auto/API alternatives. Supplier waveform manifest adapter remains intact.
* Added isolated CPU spectral adapters for DPDF/Call V4 with official STFT/ISTFT windows, recurrent state, signature checks, exact model integrity and native delay verification. No Torch/librosa/ASR framework was installed.
* Extended the existing causal benchmark with integer perf_counter_ns timestamps, intended and actual arrival, sleep overshoot, queued service/backlog, adapter/resampling/other processing, native buffering and observed GC pauses. Absolute deadlines already existed and are retained. Sample-level statistics/large allocations now occur after the timed stream instead of between callbacks. Output-return times retain all observed delay.
* Added actual-neural partition/isolation/reset/flush/offline/fallback tests plus timing-oracle and bad-asset checks. Raw benchmark JSON/CSV, actual HTTP captures, sample attribution, OpenAPI and team handoff are included.

## Structural delay and upstream checks

See the comparison for exact source/model hashes, tensor signatures/architecture, licenses and5model/profile rows. DPDF's official variable-output first20ms input buffer is distinct from measured40ms spectral waveform shift; fixed-hop50ms waveform shift +10ms framing yields60ms before compute, even at native8k. Call V4 uses past32ms history and an asymmetric10ms synthesis window;5ms waveform lag plus5ms native framing matches10ms native first availability, before telephone resampling/caller batching. Legacy's true historical architecture removes the modern extra10ms delayed-X hop without modifying source or weights. The measured479sample correlation peak is conservatively represented as480samples, not rounded down to improve results.

For10ms callers the conservative structural source-capture bound before service is native waveform delay + paired FIR group delay + max(native frame,caller chunk): modern32.5ms, DPDF60ms, Call17.5ms, legacy22.5ms. Exact earliest/last samples vary by frame/caller phase; the measured per-sample maximum, not this metadata formula, determines acceptance. Native/window accumulation is preserved in output scheduling. Alignment removal in saved files never erases time that elapsed before live `process()` returns.

## Every controlled and paced repeat

All latency percentiles use live samples including startup; EOS/flush has its own distribution in raw JSON and is not used to conceal live delay. First return is the event timestamp of the first nonempty actual output; it is measured from start of source capture, not from session construction. Session initialization is separately recorded. Units ms.

| Engine | Mode | Caller ms | Repeat | P50 | P95 | P99 | Maximum | First output return | Init |
|---|---|---|---|---|---|---|---|---|---|
| rnnoise | controlled | 2.5 | 1 | 29.128 | 33.629 | 34.029 | 34.322 | 31.695 | 4.954 |
| rnnoise | controlled | 2.5 | 2 | 29.129 | 33.630 | 34.026 | 34.364 | 31.790 | 4.953 |
| rnnoise | controlled | 2.5 | 3 | 29.165 | 33.667 | 34.067 | 34.395 | 31.987 | 5.035 |
| rnnoise | controlled | 5 | 1 | 29.161 | 33.661 | 34.060 | 35.070 | 32.487 | 6.735 |
| rnnoise | controlled | 5 | 2 | 29.113 | 33.614 | 34.009 | 34.378 | 31.818 | 4.910 |
| rnnoise | controlled | 5 | 3 | 29.117 | 33.620 | 34.015 | 34.358 | 31.719 | 4.946 |
| rnnoise | controlled | 10 | 1 | 29.151 | 33.652 | 34.044 | 34.340 | 31.831 | 4.815 |
| rnnoise | controlled | 10 | 2 | 29.144 | 33.645 | 34.044 | 34.392 | 31.773 | 5.109 |
| rnnoise | controlled | 10 | 3 | 29.138 | 33.642 | 34.040 | 34.475 | 31.758 | 5.177 |
| rnnoise | controlled | 20 | 1 | 35.521 | 44.557 | 45.369 | 45.765 | 43.304 | 5.008 |
| rnnoise | controlled | 20 | 2 | 35.552 | 44.579 | 45.387 | 45.888 | 43.275 | 4.916 |
| rnnoise | controlled | 20 | 3 | 35.531 | 44.558 | 45.372 | 45.931 | 43.253 | 4.880 |
| rnnoise | paced | 2.5 | 1 | 29.945 | 34.448 | 34.922 | 37.593 | 32.628 | 4.907 |
| rnnoise | paced | 2.5 | 2 | 29.965 | 34.475 | 35.014 | 41.834 | 32.333 | 5.298 |
| rnnoise | paced | 2.5 | 3 | 30.019 | 34.556 | 36.342 | 53.068 | 32.619 | 5.261 |
| rnnoise | paced | 5 | 1 | 30.100 | 34.606 | 35.097 | 38.787 | 32.699 | 4.861 |
| rnnoise | paced | 5 | 2 | 30.082 | 34.587 | 35.074 | 35.535 | 32.253 | 4.884 |
| rnnoise | paced | 5 | 3 | 30.102 | 34.606 | 35.110 | 35.632 | 32.679 | 4.787 |
| rnnoise | paced | 10 | 1 | 30.089 | 34.593 | 35.085 | 35.735 | 32.823 | 5.197 |
| rnnoise | paced | 10 | 2 | 30.118 | 34.623 | 35.130 | 35.694 | 32.615 | 4.960 |
| rnnoise | paced | 10 | 3 | 30.105 | 34.610 | 35.105 | 35.649 | 32.599 | 4.910 |
| rnnoise | paced | 20 | 1 | 36.703 | 45.747 | 46.614 | 47.238 | 43.951 | 4.978 |
| rnnoise | paced | 20 | 2 | 36.668 | 45.700 | 46.552 | 47.182 | 44.570 | 5.093 |
| rnnoise | paced | 20 | 3 | 36.665 | 45.705 | 46.568 | 47.441 | 43.953 | 4.846 |
| dpdfnet_8k | controlled | 2.5 | 1 | 58.155 | 62.654 | 63.059 | 64.670 | 63.178 | 163.287 |
| dpdfnet_8k | controlled | 2.5 | 2 | 58.110 | 62.610 | 63.009 | 63.343 | 63.316 | 162.073 |
| dpdfnet_8k | controlled | 2.5 | 3 | 58.203 | 62.703 | 63.119 | 63.816 | 63.417 | 162.455 |
| dpdfnet_8k | controlled | 5 | 1 | 58.113 | 62.613 | 63.009 | 63.504 | 63.420 | 157.286 |
| dpdfnet_8k | controlled | 5 | 2 | 58.086 | 62.586 | 62.981 | 63.312 | 63.160 | 162.036 |
| dpdfnet_8k | controlled | 5 | 3 | 59.233 | 293173.110 | 293398.061 | 293427.399 | 63.201 | 161.531 |
| dpdfnet_8k | controlled | 10 | 1 | 60.228 | 116.617 | 158.872 | 174.574 | 63.866 | 201.570 |
| dpdfnet_8k | controlled | 10 | 2 | 60.000 | 65.185 | 67.100 | 73.021 | 63.585 | 178.315 |
| dpdfnet_8k | controlled | 10 | 3 | 59.473 | 64.285 | 65.418 | 67.257 | 63.717 | 241.559 |
| dpdfnet_8k | controlled | 20 | 1 | 69.238 | 78.896 | 81.193 | 85.280 | 67.453 | 198.852 |
| dpdfnet_8k | controlled | 20 | 2 | 69.193 | 79.289 | 81.684 | 87.109 | 67.029 | 217.028 |
| dpdfnet_8k | controlled | 20 | 3 | 67.108 | 76.183 | 79.194 | 85.149 | 67.395 | 227.864 |
| dpdfnet_8k | paced | 2.5 | 1 | 58.945 | 63.445 | 63.929 | 64.751 | 63.984 | 167.543 |
| dpdfnet_8k | paced | 2.5 | 2 | 59.089 | 63.589 | 64.087 | 65.335 | 63.824 | 154.432 |
| dpdfnet_8k | paced | 2.5 | 3 | 58.954 | 63.454 | 63.925 | 64.602 | 63.488 | 156.906 |
| dpdfnet_8k | paced | 5 | 1 | 60.030 | 64.770 | 67.114 | 77.103 | 65.118 | 1006.410 |
| dpdfnet_8k | paced | 5 | 2 | 59.644 | 64.156 | 65.111 | 67.931 | 65.018 | 212.410 |
| dpdfnet_8k | paced | 5 | 3 | 60.440 | 65.622 | 68.434 | 76.166 | 64.577 | 282.684 |
| dpdfnet_8k | paced | 10 | 1 | 59.711 | 64.218 | 64.927 | 67.073 | 64.861 | 174.024 |
| dpdfnet_8k | paced | 10 | 2 | 59.593 | 64.096 | 64.638 | 65.385 | 64.593 | 157.315 |
| dpdfnet_8k | paced | 10 | 3 | 60.002 | 64.613 | 66.382 | 69.805 | 64.772 | 235.523 |
| dpdfnet_8k | paced | 20 | 1 | 69.077 | 78.541 | 87.894 | 102.596 | 68.425 | 260.751 |
| dpdfnet_8k | paced | 20 | 2 | 68.348 | 77.439 | 79.980 | 84.133 | 67.229 | 215.295 |
| dpdfnet_8k | paced | 20 | 3 | 69.173 | 78.284 | 80.695 | 84.609 | 80.906 | 211.709 |
| call_v4 | controlled | 2.5 | 1 | 10.738 | 12.989 | 13.154 | 13.457 | 10.869 | 20.363 |
| call_v4 | controlled | 2.5 | 2 | 10.741 | 12.992 | 13.157 | 13.408 | 10.819 | 20.183 |
| call_v4 | controlled | 2.5 | 3 | 10.742 | 12.992 | 13.153 | 13.431 | 10.928 | 21.359 |
| call_v4 | controlled | 5 | 1 | 10.772 | 13.023 | 13.223 | 14.184 | 10.875 | 20.576 |
| call_v4 | controlled | 5 | 2 | 10.810 | 13.062 | 13.371 | 14.361 | 11.151 | 23.093 |
| call_v4 | controlled | 5 | 3 | 10.759 | 13.009 | 13.181 | 13.450 | 11.006 | 20.922 |
| call_v4 | controlled | 10 | 1 | 13.971 | 18.479 | 19.003 | 25.381 | 11.716 | 20.236 |
| call_v4 | controlled | 10 | 2 | 13.867 | 18.370 | 18.767 | 20.189 | 12.421 | 26.160 |
| call_v4 | controlled | 10 | 3 | 13.870 | 18.373 | 18.772 | 19.145 | 11.879 | 21.299 |
| call_v4 | controlled | 20 | 1 | 20.240 | 29.286 | 30.116 | 31.622 | 23.196 | 21.293 |
| call_v4 | controlled | 20 | 2 | 20.281 | 29.321 | 30.252 | 31.636 | 24.632 | 26.037 |
| call_v4 | controlled | 20 | 3 | 20.123 | 29.173 | 29.979 | 30.743 | 23.513 | 21.512 |
| call_v4 | paced | 2.5 | 1 | 11.415 | 13.681 | 14.016 | 17.656 | 11.483 | 20.464 |
| call_v4 | paced | 2.5 | 2 | 11.412 | 13.671 | 13.986 | 14.517 | 11.685 | 20.697 |
| call_v4 | paced | 2.5 | 3 | 11.416 | 13.679 | 14.003 | 14.485 | 11.795 | 20.522 |
| call_v4 | paced | 5 | 1 | 11.558 | 13.819 | 14.145 | 14.656 | 11.916 | 20.778 |
| call_v4 | paced | 5 | 2 | 11.501 | 13.758 | 14.069 | 14.640 | 11.372 | 20.744 |
| call_v4 | paced | 5 | 3 | 11.580 | 13.851 | 14.219 | 18.105 | 11.669 | 21.202 |
| call_v4 | paced | 10 | 1 | 14.853 | 19.356 | 19.841 | 20.471 | 12.852 | 21.549 |
| call_v4 | paced | 10 | 2 | 14.818 | 19.323 | 19.807 | 20.387 | 12.684 | 20.464 |
| call_v4 | paced | 10 | 3 | 14.947 | 19.456 | 19.999 | 20.890 | 12.585 | 20.259 |
| call_v4 | paced | 20 | 1 | 21.724 | 30.783 | 32.093 | 35.070 | 24.069 | 20.031 |
| call_v4 | paced | 20 | 2 | 21.668 | 30.727 | 31.848 | 35.511 | 23.854 | 26.912 |
| call_v4 | paced | 20 | 3 | 21.518 | 30.565 | 31.485 | 35.167 | 24.494 | 28.121 |
| rnnoise_legacy | controlled | 2.5 | 1 | 18.094 | 22.596 | 22.981 | 23.375 | 20.684 | 4.639 |
| rnnoise_legacy | controlled | 2.5 | 2 | 18.087 | 22.589 | 22.975 | 23.311 | 20.680 | 4.864 |
| rnnoise_legacy | controlled | 2.5 | 3 | 18.091 | 22.593 | 22.980 | 23.991 | 20.681 | 4.753 |
| rnnoise_legacy | controlled | 5 | 1 | 18.271 | 22.773 | 23.276 | 25.684 | 21.055 | 7.816 |
| rnnoise_legacy | controlled | 5 | 2 | 18.210 | 22.711 | 23.166 | 23.743 | 21.366 | 7.350 |
| rnnoise_legacy | controlled | 5 | 3 | 18.412 | 22.916 | 23.430 | 25.514 | 20.674 | 5.532 |
| rnnoise_legacy | controlled | 10 | 1 | 18.095 | 22.598 | 22.983 | 23.239 | 20.684 | 4.835 |
| rnnoise_legacy | controlled | 10 | 2 | 18.101 | 22.602 | 22.987 | 23.268 | 20.656 | 4.738 |
| rnnoise_legacy | controlled | 10 | 3 | 18.095 | 22.600 | 22.988 | 23.261 | 20.670 | 4.789 |
| rnnoise_legacy | controlled | 20 | 1 | 23.483 | 32.545 | 33.347 | 33.811 | 21.252 | 5.105 |
| rnnoise_legacy | controlled | 20 | 2 | 23.712 | 32.759 | 33.587 | 34.595 | 21.190 | 5.016 |
| rnnoise_legacy | controlled | 20 | 3 | 23.628 | 32.692 | 33.490 | 34.219 | 21.205 | 5.581 |
| rnnoise_legacy | paced | 2.5 | 1 | 18.750 | 23.252 | 23.711 | 24.220 | 21.460 | 4.718 |
| rnnoise_legacy | paced | 2.5 | 2 | 18.745 | 23.249 | 23.706 | 24.300 | 21.301 | 4.700 |
| rnnoise_legacy | paced | 2.5 | 3 | 18.789 | 23.310 | 23.817 | 34.907 | 21.237 | 4.803 |
| rnnoise_legacy | paced | 5 | 1 | 18.818 | 23.322 | 23.779 | 24.669 | 21.365 | 5.253 |
| rnnoise_legacy | paced | 5 | 2 | 18.808 | 23.310 | 23.764 | 24.549 | 21.614 | 4.636 |
| rnnoise_legacy | paced | 5 | 3 | 18.905 | 23.410 | 23.960 | 27.755 | 21.265 | 4.883 |
| rnnoise_legacy | paced | 10 | 1 | 18.907 | 23.409 | 23.865 | 24.302 | 21.290 | 4.784 |
| rnnoise_legacy | paced | 10 | 2 | 18.976 | 23.479 | 23.970 | 26.262 | 21.482 | 5.114 |
| rnnoise_legacy | paced | 10 | 3 | 18.877 | 23.378 | 23.852 | 24.414 | 21.628 | 5.054 |
| rnnoise_legacy | paced | 20 | 1 | 24.476 | 33.538 | 34.372 | 35.950 | 22.216 | 4.876 |
| rnnoise_legacy | paced | 20 | 2 | 24.542 | 33.604 | 34.471 | 39.761 | 22.174 | 4.862 |
| rnnoise_legacy | paced | 20 | 3 | 24.453 | 33.521 | 34.359 | 35.297 | 21.721 | 4.680 |

## Steady-state and component timing

The following diagnostic summarizes10ms callers after the first100ms of source samples; this startup exclusion is only a separate steady-state description. The acceptance table above includes startup and uses every original maximum. P50/P95/P99 below pool the three short runs; final column is the maximum. Model-only is adapter service including format conversion and, for spectral models, FFT/state work; pure ORT and spectral cumulative times are separately in raw model metadata. Component maxima need not occur on the same call and must not be added as if independent budgets.

| Engine | Mode | Steady P50 / P95 / P99 / max ms | Model-adapter mean / max ms |
|---|---|---|---|
| rnnoise | controlled | 29.143 / 33.646 / 34.043 / 34.475 | 1.388 / 2.060 |
| rnnoise | paced | 30.102 / 34.605 / 35.106 / 35.735 | 1.388 / 2.060 |
| dpdfnet_8k | controlled | 59.943 / 65.896 / 140.115 / 174.574 | 2.973 / 3.616 |
| dpdfnet_8k | paced | 59.772 / 64.294 / 65.433 / 69.805 | 2.973 / 3.616 |
| call_v4 | controlled | 13.898 / 18.407 / 18.813 / 25.381 | 0.569 / 2.084 |
| call_v4 | paced | 14.872 / 19.377 / 19.887 / 20.890 | 0.569 / 2.084 |
| rnnoise_legacy | controlled | 18.098 / 22.600 / 22.986 / 23.268 | 0.293 / 0.444 |
| rnnoise_legacy | paced | 18.921 / 23.425 / 23.897 / 26.262 | 0.293 / 0.444 |

## Scheduling investigation

`input_ready_ms`/intended_arrival_relative_ns is when the final sample of an intended caller chunk has been captured. `actual_arrival_relative_ns` is entry to processing after waiting or prior work. `return_relative_ns` is actual process return (controlled mode uses serialized measured service on a virtual intended schedule). The primary sample-capture metric retains late arrivals and queueing. `latency_from_actual_source_chunk_arrival` is a secondary diagnostic and cannot replace capture latency. `previous_return_backlog_ms` captures preceding output past the next deadline; `harness_between_calls_ms` captures measurement work before waiting. `sleep_deadline_overshoot_ms` only records a positive actual wake beyond that same absolute deadline when a sleep was requested. GC callbacks observe pauses without disabling GC; raw history is bounded. These effects overlap, so no causal decomposition is inferred by adding unrelated maxima.

| Engine / paced10ms repeat | Capture max ms | Entry lateness max | Sleep overshoot max | Prior-return backlog max | Between-call harness max | Adapter max | Resampling max | Other process max | Largest observed GC pause |
|---|---|---|---|---|---|---|---|---|---|
| rnnoise /1 | 35.735 | 2.681 | 1.114 | 2.654 | 0.044 | 1.807 | 0.413 | 0.452 | 0.084 |
| rnnoise /2 | 35.694 | 2.048 | 1.213 | 2.020 | 0.039 | 1.881 | 0.266 | 0.419 | 0.000 |
| rnnoise /3 | 35.649 | 2.306 | 1.021 | 2.282 | 0.038 | 1.854 | 0.338 | 0.493 | 0.000 |
| dpdfnet_8k /1 | 67.073 | 4.367 | 1.041 | 4.312 | 0.056 | 6.069 | 0.029 | 0.850 | 0.000 |
| dpdfnet_8k /2 | 65.385 | 3.745 | 1.050 | 3.718 | 0.043 | 4.741 | 0.153 | 0.578 | 0.000 |
| dpdfnet_8k /3 | 69.805 | 4.613 | 3.931 | 4.587 | 0.198 | 8.113 | 0.216 | 2.430 | 0.170 |
| call_v4 /1 | 20.471 | 1.482 | 1.085 | 1.456 | 0.074 | 1.525 | 0.459 | 0.689 | 0.000 |
| call_v4 /2 | 20.387 | 2.051 | 0.941 | 2.024 | 0.039 | 1.563 | 0.455 | 0.676 | 0.041 |
| call_v4 /3 | 20.890 | 1.735 | 1.075 | 1.682 | 0.101 | 2.010 | 0.550 | 0.730 | 0.000 |
| rnnoise_legacy /1 | 24.302 | 0.954 | 0.951 | 0.442 | 0.047 | 0.492 | 0.304 | 0.611 | 0.086 |
| rnnoise_legacy /2 | 26.262 | 2.931 | 2.924 | 0.813 | 0.090 | 0.702 | 0.611 | 0.692 | 0.000 |
| rnnoise_legacy /3 | 24.414 | 1.021 | 1.017 | 0.888 | 0.040 | 0.483 | 0.291 | 0.475 | 0.000 |

Python3.11's [official sleep documentation](https://docs.python.org/3.11/library/time.html#time.sleep) describes a Windows high-resolution waitable timer and explicitly allows longer sleep from scheduling. This is not evidence of a measured fixed15.6ms limitation or a timer-setting fault. No global timer setting was queried or changed. `perf_counter` reports the local monotonic clock metadata in each JSON. We use absolute deadlines and re-sleep after an early wake, never a spin loop. Native/ONNX sessions initialize before the live clock, with one-core sequential runtimes; no hidden model worker oversubscription was permitted. RSS sampler/harness/OS tasks still affect a finite run.

The old Phase3 paced46.097ms versus controlled35.673ms cannot be exactly retroactively attributed because its timeline did not record all new arrival fields. Fresh modern paired measurements show a smaller gap and explicit positive wake/queue contributions. Legacy2.5ms repeat3 has11.201ms scheduler lateness and34.907ms capture maximum; that scheduling excursion is retained even though typical service is fast. No samples/runs/outliers were discarded, latency metadata reduced, or actual arrival delays subtracted to claim success.

## Native build and trust chain

No compiler was initially on PATH. TrustedOBS2023-11-03 dependencies archive60,842,081B, SHA`d0825a6fb65822c993a3059edfba70d72d2e632ef74893588cf12b1f0d329ce6`, verified against [OBS30.0.0 buildspec](https://github.com/obsproject/obs-studio/blob/30.0.0/buildspec.json), contained a static library only; it could not supply the required DLL and was not installed. [The build recipe](https://github.com/obsproject/obs-deps/blob/2023-11-03/deps.windows/30-rnnoise.ps1) identifies historicalXiph2938bcf/PR88. Its remote Git commands were inspected as text, never executed.

After explicit user approval, the official Zig0.15.2 portable ZIP was downloaded into ignored work, verified against publisher SHA before extraction/execution, and never added to PATH/registry or installed system-wide. Initial transfer truncation was detected and resumed via bounded HTTP ranges; only the complete checksum-matching file was executed. The normal `zig cc` wrapper failed `Unexpected`, including a tiny canary; a capped90s attempt was stopped. Standalone Clang `-cc1`, assembler and LLD entrypoints in the same approved executable succeeded. Seven unmodified pinnedCfiles are compiled sequentially under one-core affinity with15s step caps. A normal `sin`/`cos` separation flag avoids unavailable GNU `sincos` fusion in WindowsMSVCRT. Stack probing is retained using the exact approved compiler-runtime routine, SHA`968cff3a1f91e64c8e1fbc1d95298418569d8a462d593f04ed1df42ceffbe112`; only Zig string escaping is removed from assembly. C-only `/noentry` DLL imports the OS CRT, requires no system install, and contains no global C++ constructor startup.

Two original builds were byte-identical; the shipped `scripts/build_legacy_rnnoise.py` independently reproduced the same118,272B DLL in2.800s compile/link time (archive verification separate), SHA`428e9302016afa74748eb8e5cc8aefdc3a79e3be827d6b6fc6d7f5f1e0ae3ba8`. Historical weight array/source bytes were not altered. Exact source-file SHA/Git-blob identities are published as hashes in `handoff/model/legacy-source-manifest.json`; the weight array itself is excluded. `legacy_build.json` records original commands; `legacy_reproduction.json` records the shipped recipe. See [build/provision guide](../docs/LEGACY_RNNOISE_BUILD.md). Source BSD and compiler MIT notices do not grant unresolved model-weight commercial rights; native binary/compiler/source-weight arrays are excluded from Git/ZIP/bundle.

## Regression, interfaces and compatibility

**120 passed,0 failed,0 errors,0 skipped** in the combined isolated regression run (`final-tests.xml`), including all 106 original tests and 14 new cases. Main default suite111cases includes5 new latency/integrity tests; nine actual-neural candidate/legacy cases reside in `tests_rescue/` and are run explicitly with locally provisioned assets and CPUORT. No skipped/mocked case is counted as neural inference. Existing mock/oracle cases verify contracts, not model quality. The earlier115-case report predates the four legacy tests. One intermediate invocation mistakenly used main venv without ORT:4optional ONNX cases failed for missing module; corrected isolated execution passed all 120. That diagnostic is retained as `wrong-environment-tests.xml`, not presented as a current passing run.

Actual temporary localhost Uvicorn checks: health200, models200 with unchanged default, explicit legacy enhance 200, actual WAV result exact21525samples/8kHz/PCM16, metrics200, legacy benchmark 200, rejectedCallV4choice422. CLI exit0 and output WAV bytes equal HTTP (`d0d62ea54771b1a68e897a8ca69de55639b78e186bc327fae6a4f3b05a173099`). Captures in `handoff/frontend/latency_rescue/`, fresh OpenAPI in `handoff/frontend/openapi.json`; existing Phase3 captured responses preserved. Offline actual native inference succeeded with Python socket.connect/urlopen denied; this is not a system-firewall/native-sandbox claim. Controlled native failure after real frames has explicit fallback metadata in tests. Hash mismatch is rejected before native/ORT loading. Independent state/reset/flush/chunk partitions and full output alignment were tested. Exact public preview audio and attribution are in `samples/latency_rescue_manifest.json`.

Both main and isolated `pip check`: No broken requirements found. The final tests emit two existing deprecation warnings: Starlette TestClient uses the deprecated httpx integration, and audioop is deprecated for Python 3.13. Neither is a test failure; Python 3.11 remains required and the project excludes Python >=3.13. No unrelated dependency migration was introduced. NumPy1.26.4/SciPy1.14.1/API versions remain unchanged. Only isolatedORT1.32.0 CPU, flatbuffers25.12.19 andprotobuf7.36.2 were added; no Torch, librosa, training framework or CUDA package. NumPy2.4.6 appeared in an initial resolver plan but was never installed; the actual isolated environment reuses the compatible existing numerical packages using a local .pth. Existing optional ONNX declaration remains broad for supplier compatibility; a new comparison-only requirements pin records tested versions. Initial availableRAM3,818,139,648B, diskfree12,259,635,200B; later availableRAM4,039,352,320B, diskfree11,401,035,776B (`environment.json`). No individual asset exceeded500MB. Portable compiler92.6MB had explicit approval. No temperature sensor/thermal guarantee is claimed. Bounds on session buffers/history and test-limited workloads remain;10ms RSS sampling alone cannot certify indefinite memory stability.

## Integration, rollback and pending owner inputs

Development selection: `python cli.py enhance --input samples/development_noisy.wav --output work/legacy-preview.wav --model rnnoise_legacy`; HTTP multipart`file` to `/api/audio/enhance?model=rnnoise_legacy&wet=0.8`. Use inventory/readiness first; output must remain marked neural and fallback:false before labeling it verified. The verified native DLL must be provisioned separately. For low-latency sessions use10 ms / 80 sample telephone chunks;20ms callers fail the target. File HTTP request duration is not live device/network latency. Rollback is selecting`rnnoise` or`auto`, requiring no code/history change. Do not silently change the UI default based only on timing.

Supplier waveform model interface/manifests and deployment ASR boundary are preserved; DPDF/Call spectral contracts are dedicated experimental adapters, not arbitrary supplier substitutes. Hassani/frontend receives actual new captures/OpenAPI and explicit profile warnings; Claverfred/model owner still supplies the actual fine-tuned model, signature/state/delay vectors and license declaration. Existing recording kit supplies consent guide, invented sample sentences, transcript template and dataset folders. No suitable new multilingual development recording/transcript became available; Swahili/mixed preservation and WER remain pending. Quantum's locked official clips remain strictly separate and unused for development/optimization.

Remaining external dependencies: explicit RNNoise weight rights/provenance statement from the owner; representative consented speech/transcripts and human review; actual supplier model/ASR hypotheses; independent Linux execution/build provenance (this exact native build is Windows-only); mentor/Quantum official evaluation and business acceptance on held-out data. No fabricated multilingual/WER, Linux, commercial or official acceptance is reported. No external messages were sent.

## Local Git and delivery

Changes are committed locally on the existing branch; all 18 baseline commits and original 106 test assertions are preserved. No remote configured or operation/push performed. Source ZIP is generated from final committed HEAD, excludes binaries/virtualenvs/private data/work and preserves original paths. Bundle contains complete local history and is independently restored into a new bare object database, then full-fsck/HEAD/count checked. Delivery manifest identifies final HEAD, commit count, all archived source hashes and downloadable file SHA256 values. Downloaded report copy includes post-commit facts; committed report intentionally avoids a self-referential final commit hash. Historical phase reports are evidence for their dates; this report is the current latency-rescue authority.
