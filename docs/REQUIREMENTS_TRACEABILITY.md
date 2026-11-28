# Requirements traceability after Phase 2

| Requirement | Current implementation | Verification | Status / limit |
|---|---|---|---|
| FR01/02 ingestion/validation | ingestion/config/exceptions | original audio tests retained | WAV/array/PCM, strict/conversion/size/format/numeric/silence/clipping validated |
| FR03 preprocessing | persistent high-pass/fixed gain | chunk/isolation/duration tests | no per-chunk loudness normalization |
| FR04 stateful resampling | float32 causal upfirdn + offline polyphase | six conversion ratios, original FIR oracle, partition/phase/alias tests | same FIR design/length; about 2x faster resampling; no language-preservation proof |
| FR05 development simulation | seeded noise/SNR, G.711, bandwidth/packet loss | original metrics/simulation tests | synthetic conditions explicitly labeled; no new authentic multilingual data |
| FR06 neural engines | standalone pinned RNNoise; official DFN3 file process | seven neural-marked cases, real API/output checks | CPU/offline working; DFN streaming and lower-delay replacement pending |
| FR07 preservation/fallback | aligned dry path, clipping guard, gain transition | injected transition test; actual signal-level comparisons | fallback is passthrough; multilingual/WER/listening pending |
| FR08 future model | strict ONNX manifest/hash/runtime contract | original mock runtime + invalid contract/hash tests | real Claverfred artifact/runtime validation pending; no export/training |
| FR09 long streaming | separate lifetime, bounded FIR/frame/dry/history state | five-minute cheap-engine test, native isolation and causal tests | caller-managed default lifetime; no hard scheduling/RSS guarantee |
| FR10 Python API | clean_audio, file/array/PCM/session | original interfaces/format tests retained | 8 kHz mono PCM16 file/byte boundaries and exact sample counts |
| FR11 CLI | nine commands/help | actual smoke script plus native benchmark command | all operational; WER only with real supplied references/hypotheses |
| FR12 API | contract 1.1, bounded admission/jobs/results, readiness | original API tests + eight new resource/readiness cases | frontend local integration ready; public deployment/adoption not authorized |
| P2 latency methodology | causal clocks/events, correlation, explicit classifier | known-delay oracle, actual RNNoise 2.5/5/10/20ms, paced run | <30ms Not achieved; estimates distinct from observed maxima |
| P2 CPU throughput | polyphase, fewer concatenations, native buffers/pointers | paired original Git source and one-core benchmark | >=5x file/stream achieved locally; variability recorded |
| P2 dependency cleanliness | verified native extraction without provider install | actual fresh wheel extraction/inference, setup, pip check | clean runtime dependencies; binary license question separate |
| P2 API resources | pre-body admission, deadlines, cancellation slot retention | concurrent, timeout, cancellation, storage, disconnect tests | one expensive job/two uploads/eight requests; no hard native preemption |
| P2 licensing | model/code/provider/audio review | upstream primary sources and asset hashes | RNNoise weight rights/provenance adoption blocker; DFN code/weights explicitly licensed |
| P2 multilingual | public-source investigation + private recording kit | FLEURS retrieval failures recorded; blank templates/prompts | preservation/WER pending actual authorized data; official set untouched |
| P2 Linux | updated pinned provisioner/setup/deployment guide | Linux wheel-member range inspection only | actual Linux execution pending; WSL inventory inaccessible |
| Official WER / clean safety / key details | private aggregate evaluator | scoring-unit/fixture checks only | all official targets pending startup data, ASR, labels and Wilson acceptance |
| History/privacy | original ancestors, local incremental commits, ignored assets/data | Git ancestor/status/remotes/archive/bundle checks | no remote/push; final commit/hash/count in Phase 2 delivery manifest |


## Final Phase 3 handoff

Current implementation/evidence supersedes historical counts/timings above: [final implementation](../FINAL_IMPLEMENTATION_REPORT.md), [acceptance](../reports/FINAL_ACCEPTANCE_REPORT.md), [benchmark](../reports/FINAL_BENCHMARK_REPORT.md), [team handoff](../handoff/README.md). Final suite 106 passed,0 failures/errors/skips; actual HTTP and both neural engines verified. Strict 30 ms not achieved; representative/official WER, actual supplier model/ASR and Linux execution pending. RNNoiseweight rights remain unresolved. [Final investigation](../reports/final/LATENCY_AND_LICENSING.md) and [dependency/security review](../reports/final/SECURITY_AND_DEPENDENCIES.md) record current primary-source checks, patchedAPIdependencies and exact limitations. Use the new handoff paired evaluator for JSON/CSV/Markdown; the legacy JSON-list evaluator remains compatible.
