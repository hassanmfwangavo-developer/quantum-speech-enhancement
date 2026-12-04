## Final focused CPU pass — December 4, 2026

Retained only a float32 grouped-convolution matrix kernel. The predeclared 10.7625-second full-stream confirmation improved 2.249× → 2.361× (4.99% geometric paired gain), with all three pairs improving. Short-fixture results were mixed and are preserved; this is not an unconditional gain. **5× remains unmet.** New short-fixture maxima are 49.676 ms controlled and 84.855 ms paced; supplier algorithmic latency remains 40 ms and under 30 ms fails. Original weights, lookahead, all 25 starting commits and all 145 existing tests are preserved. Final suite: **155 passed**.

Preallocated ring/input/state and copy-elision trials were rejected after a negative isolated ablation. Native waveform error remains below 8e-9; 60-second output was byte-identical to baseline with fixed state and flat sampled RSS. Real localhost API/CLI and offline public-digit streaming ASR checks passed. The Run B and frozen sim_v1/dev workflows are prepared, but actual Run B/data/production-ASR/representative acceptance remain pending. Five official QI clips were not accessed. Full measurements and every repeat are in the latest CPU performance report; earlier results below are historical.

[Full CPU report](../reports/CPU_PERFORMANCE_OPTIMIZATION_REPORT.md).

<!-- CPU_PERFORMANCE_PASS_END -->

# Current presentation — December 8, 2026

Use the updated [developer presentation guide](../DEVELOPER_PRESENTATION_GUIDE.md) for the final presentation. It covers current ft_v1 stateful inference, 145 tests, measured performance failures, preliminary FLEURS diagnostics and pending owner decisions. The earlier presentation text below is preserved as historical material.

<!-- CURRENT_STATEFUL_UPDATE_END -->

# Gloria's technical presentation guide

## Thirty-second introduction

Quantum's telephone recognizer can struggle when background noise or a quiet caller obscures words. My component cleans the audio before the existing recognizer, locally on a CPU. It accepts telephone WAV or PCM, validates it, preserves processing state during calls, and returns the same telephone format. RNNoise streaming and DeepFilterNet file inference work. The final short one-core test exceeded five times real time, but the strict 30 millisecond streaming target failed. Official Swahili/mixed-language recognition and startup adoption still need independent evaluation.

## One minute on Gloria's responsibilities

I implemented ingestion, validation, PCM conversion, filtering/resampling, neural adapters, streaming frame/state management, output safety, the reusable Python interface, CLI and FastAPI integration backend. I tested real neural inference, malformed inputs, state isolation, fallbacks, resource limits and HTTP integration. I measured throughput separately from actual causal latency and documented the limitations. I also prepared a consented recording importer, a frozen private evaluator, model acceptance tools, handoffs and a reproducible demo. Claverfred owns training/fine-tuning/export; Hassani owns the complete dashboard; Wilson owns startup data, rights and business adoption. I did not perform their unfinished work or tune on official clips.

## Explain the audio chain

Noise can come from streets, crowds, fans, wind, microphones and limited recording level. Telephone bandwidth and codecs remove detail; packet loss removes samples. ASR maps sound to words, so interference and missing cues can change names/numbers even when a person finds the call understandable. Enhancement estimates a cleaner waveform; recognition estimates text. Echo cancellation instead needs a reference of the far-end speaker to subtract echo; this project does not implement that. Lost speech cannot reliably be reconstructed from silence without guessing.

| Concept | Plain explanation and project example |
|---|---|
|8 kHz telephone audio|8,000 measurements per second; frequencies above 4 kHz cannot be represented without aliasing. Traditional narrowband telephony focuses roughly 300–3400 Hz. Upsampling does not restore missing high frequencies |
|PCM16|Signed 16 bit sample values-32768..32767, little endian. Mono 8 kHz uses 16,000 audio bytes/s before headers.10 ms=80 samples=160 bytes |
|Ingestion|Read WAV headers or receive bytes/arrays; identify sample rate, channels, width and length before processing |
|Validation|Reject empty/truncated/oversized/unsupported audio, nonfinite arrays and incomplete PCM samples. The HTTP API requires strict 8 kHz mono 16 bit PCM |
|Normalization|Convert integer samples to roughly-1..1 float values. This is a numeric representation, not automatic loudness boosting; `32768` corresponds to full scale |
|Digital filtering|Compute an output from current/past samples; the gentle persistent high-pass removes DC/low rumble and fixed gain is explicit |
|FIR|A weighted sum of a finite sample history. Linear-phase symmetry gives predictable delay; removing taps changes rejection as well as speed |
|Upsampling|Increase sample rate by inserting/interpolating values through a filter; here 8→48 kHz fits RNNoise's native interface |
|Downsampling|Low-pass first, then retain fewer samples; here 48→8 kHz returns telephone audio |
|Anti-aliasing|Suppress frequencies above the new Nyquist limit before downsampling so they do not fold into speech frequencies |
|Polyphase resampling|Calculate only filter phases needed for outputs instead of filtering every inserted zero. Phase/history persist across chunks |
|Neural enhancement|Use trained parameters and signal features to estimate suppression. It can attenuate speech too; better noise suppression alone is insufficient |
|RNNoise|Hybrid DSP/recurrent neural denoiser,48 kHz/480 sample hop in this adapter; actual native waveform lag 20 ms. Provider 0.4.6 is not a verified trained-weight version |
|DeepFilterNet3|Neural deep filtering with explicit upstream code/weight rights. This project's 0.5.6 Rust/tract wrapper runs files, not a live streaming adapter |
|Streaming|Process incoming chunks while retaining FIR, model and partial-frame state. Reset for a new caller and flush once at end |
|Frame accumulation|A model cannot run until its full native frame arrives. Tiny caller chunks do not erase the model's frame requirement |
|Lookahead|Future audio the algorithm must wait for. It cannot be removed by faster Python or ordinary fine-tuning |
|Algorithmic delay|Waveform shift introduced by analysis, model and synthesis; distinct from the time spent executing instructions |
|CPU inference|Execute already-trained parameters on the local processor. No GPU, training or paid inference API is required here |
|Real-time factor|Processing time/audio duration.0.2 means 5 xreal time; smaller is faster. Streaming throughput can be fast while output still arrives too late |
|SNR|Clean-signal energy compared with error energy against an aligned reference.10 log 10(Psignal/Perror); larger usually means lower waveform error |
|SI-SDR|Separate scaled target speech from residual error. Gain fitting makes it less sensitive to overall amplitude, so also inspect attenuation |
|WER|Word substitutions+deletions+insertions divided by reference words. It can exceed 100% with insertions; it requires genuine transcripts and ASR hypotheses |
|FastAPI|Local HTTP interface for Hassani's upload/results/metrics/dashboard integration. Open API describes requests and responses |
|Model adapter|Translate a common frame/state interface to one native/model runtime, including shape/rate/hash/delay checks |
|Dataset governance|Keep consented development data private and separate from locked official evaluation; do not turn official scores into tuning feedback |

Integration is ingestion→validation→preprocessing→resample→persistent neural frames→aligned wet/dry mixing→resample→PCM16, exposed through Python/CLI/HTTP. The frontend calls the backend; the startup's recognizer consumes raw/enhanced signals with identical ASR settings. A model adapter is replaceable only after its architecture/rights/delay/state/quality acceptance checks.

## Worked numbers and actual results

A 2.690625 s public fixture has 21,525 samples. Final file throughput 7.562 x means average finite processing about 0.356 s; streaming throughput 7.650 x means about 0.352 s. These are one-core short-workload results, not production call concurrency guarantees. Actual causal latency follows source samples from capture completion through output availability. Final controlled maxima for 2.5/5/10/20 ms callers were 34.735/36.776/35.673/45.961 ms; the paced 10 ms run maximum was 46.097 ms. **Strict<30 ms was not achieved.**

If noisy WER were 40% and enhanced WER 32%, the relative reduction would be(40-32)/40=20%. This is an arithmetic example, not a measured project score. Clean WER 10%→11% is 1 percentage-point degradation. Detail accuracy 50%→65% is 15 percentage points, not 15% relative improvement. No official scores exist here.

106 tests passed with 0 failures/errors/skips. Neural audio duration is exact and tested output clipping rate is 0 on the public fixture. RNNoise alignedSNR 8.426 dB/SI-SDR 7.773 dB and DFN 9.279/10.230 dB describe only three English digits with synthetic noise. Quiet gain 0.1 DFN clean active RMS changed-5.465 dB at wet 0.8; wet 0.5 reduced attenuation to-3.372 dB while retaining more noise. None of these numbers proves preserved Swahili words.

## Three-minute technical script

0:00 explain noisy telephone input and play the public original.0:30 play RNNoise/DFN and show the actual waveform/spectrogram preview.1:15 show CLI format preservation and recorded speed/latency, explicitly acknowledge 30 ms failure.2:00 show Swagger health/model readiness/enhance/result/metrics.2:35 show tests and each teammate's handoff, then assign external data/model/server/rights gates. Use [exact commands](../handoff/demo/README.md); do not rerun a long benchmark or claim listening tests that did not happen.

## Mentor/judge questions

1. **What did you build?** The local audio pipeline, adapters, streaming state, Python/CLI/backend interfaces and validation/evidence/handoffs.
2. **Did you train the model?** No. Claverfred owns training/export; this phase used existing verified pretrained engines.
3. **Is noise suppression speech recognition?** No; it outputs audio. ASR outputs text and must be evaluated separately.
4. **Why 8 kHz?** It matches the startup's telephone interface; higher-rate models need resampling without inventing lost detail.
5. **Does upsampling improve bandwidth?** It changes representation for compatibility, not the information in the original call.
6. **Why keep filter history?** Resetting on every chunk causes boundary artifacts and inconsistent output.
7. **What makes it neural?** Actual trained RNNoise/DFN computations run; DSP/passthrough diagnostics are explicitly non-neural.
8. **Did 30 ms pass?** No. Current structural delay 32.5 ms precedes compute; final paced maximum 46.097 ms.
9. **Did 5 xpass?** Yes on the verified finite one-core fixture:7.562 xfile and 7.650 xstreaming.
10. **Why can fast throughput still have high latency?** A buffered algorithm can process faster than arrival but must still wait for future samples/windows.
11. **Could smaller chunks solve it?** They reduce caller batching, but cannot remove native frame/lookahead and filter delay.
12. **Could fine-tuning solve delay?** Changing weights normally preserves the architecture's window/lookahead; an architectural redesign/export is needed.
13. **Why reject shorter FIRs?** Measured rejection/passband response worsened and they cannot remove the native/frame boundary blocker.
14. **Why not adopt minimum phase?** It changes frequency-dependent alignment/distortion; the measured quality tradeoff did not solve the full target.
15. **Why compare two models?** RNNoise is the working live path; DFN is a real file alternative with clearer weight rights and different quality/level behavior.
16. **Is the default commercially approved?** No. The exact RNNoise embedded-weight rights/provenance remain unresolved; a code license is insufficient.
17. **What happens when a model fails?** Explicit fallback metadata and a bounded transition; fallback is not counted as neural enhancement or target success.
18. **Can you prove Swahili/mixed speech preservation?** No representative recordings were supplied; English digits/synthetic noise cannot prove it.
19. **Are the reference transcripts real?** Public digit labels are source annotations; recording prompts are invented and must never be copied as observed transcripts without listening.
20. **Did WER improve 20%?** Official/representative WER is pending; no genuine ASR comparison was available.
21. **How do you protect clean/quiet speech?** Check clean WER, active level, duration, clipping and listening/important details. DFN's quiet-proxy attenuation remains a warning requiring real speech validation.
22. **Can you recover missing packets or remove echo?** Simple simulations exist; guaranteed lost-word recovery and reference echo cancellation are not implemented.
23. **What does a health 200 mean?** Service available. Separate readiness/fallback fields establish whether the local neural path is available.
24. **What limits abuse or accidental overload?** File/duration/chunk caps, bounded histories/results, admission limits and cooperative deadlines. This is not an internet security certification.
25. **Does cancellation stop nativeCinstantly?** No; it takes effect at cooperative boundaries, while the slot remains occupied until actual work ends.
26. **Did Linux pass?** No Linux runtime was available. A one-command acceptance script is supplied for the existing startup server.
27. **Does source ZIPinclude models/private calls?** No. Dependencies/models are provisioned separately; only licensed public audio examples are included.
28. **How do you avoid tuning on the official set?** Freeze artifact/config/ASR/split first, evaluate privately once, export aggregates, keep development recordings separate.
29. **What must Claverfred deliver?** Licensed artifact, static waveform/state contract, full delay, hashes, CPU vectors and genuine speech checks; actual model integration remains pending.
30. **What remains for the startup?** Rights/adoption decisions, representative consented speech, locked official ASR evaluation, supplier model, frontend integration and target Linux execution.

Use [final acceptance](../reports/FINAL_ACCEPTANCE_REPORT.md) and [benchmark](../reports/FINAL_BENCHMARK_REPORT.md) as the source of project claims. Present both implementation readiness and unmet acceptance criteria plainly; no completion percentage is inferred from file/test counts.
