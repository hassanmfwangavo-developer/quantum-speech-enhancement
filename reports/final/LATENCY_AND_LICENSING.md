# Final bounded architecture, licensing and data investigation

Review date:2026-11-28. No new neural binary, checkpoint, ASR model, compiler, dataset archive or system runtime was installed. The working engines and FIR remain in place. This investigation is closed for the independent phase; it does not establish a safe sub 30 ms replacement.

| Candidate | Primary evidence / contract | Decision |
|---|---|---|
| Existing RNNoise | Native 48 kHz/480 sample frames, actual measured 960 sample waveform lag 20 ms; provider 0.4.6 binary pinned, exact trained-weight version unknown | Retain development baseline; commercial adoption and uncertain binary redistribution blocked |
| Official RNNoise v 0.1 | [Historical source](https://github.com/xiph/rnnoise/blob/v0.1/src/denoise.c) uses current spectrum in synthesis; 480 sample hop/960 sample window. This suggests one fewer 10 ms hop than the newer delayed-spectrum implementation, not a verified Windows result | No approved compatible legacy binary, compiler on PATH, measured delay or exact weight-rights attestation; not adopted |
| RNNoise current/v 0.2 | [Current upstream README](https://github.com/xiph/rnnoise) separates model downloads from source. Inspected main commit 70f1d256acd4b34a572f999a05c87bf00b67730d. Tag object IDs are recorded in research JSON; they are annotated tags, not asserted commit IDs | No evidence that a smaller current checkpoint removes the delayed-spectrum architecture; no extra download |
| DTLN | [Official ONNX streaming example](https://github.com/breizhn/DTLN/blob/master/real_time_processing_onnx.py):16 kHz,512 sample analysis,128 sample hop, two networks with recurrent state and FFT/synthesis; official tree lists 1,458,237 and 2,510,010 byte ONNX assets | 8 ms hop is not total latency; 32 ms analysis context and dedicated spectral adapter need verification. README explicitly licenses code MIT; exact checkpoint rights were not separately established. No runtime/model download |
| GTCRN | [Official implementation](https://github.com/Xiaobin-Rong/gtcrn),16 kHz spectral front end; existing reviewed inference uses 512 window/256 hop | Small parameter count does not verify full pipeline delay, artifact rights or Windows CPU behavior. No checkpoint/framework installed |
| DeepFilterNet3 | [Upstream license statement](https://github.com/Rikorose/DeepFilterNet#license) explicitly includes code and weights under MIT/Apache 2.0; actual official 0.5.6 Rust/tract file executable embeds DFN3 | Verified file alternative with clearer upstream weight rights. Current adapter is file-only,30 ms compensation; does not solve live target |

RNNoise code is BSD 3-Clause; provider packaging is Apache 2.0. Neither alone proves the license/provenance of the specific embedded trained weights. [Upstream issue 284](https://github.com/xiph/rnnoise/issues/284) remained open without a maintainer clarification in inspected material. The current provider source-submodule pointer is not a build attestation for the wheel DLL. No uncertain native binaries/weights are included in the source ZIP or Git bundle. Wilson must obtain a model-specific rights/provenance statement, including commercial use and binary redistribution, or approve a clearly licensed replacement. No upstream message was sent.

Used Windows assets (identities, not grants of rights):

| Asset | Bytes | SHA 256 |
|---|---:|---|
| RNNoise 0.4.6 provider wheel |13,263,771|f34c07815581e110a84e820e7abf452578ad6d2d8af4b4178e2541d247e2d634|
| Extracted RNNoise DLL |14,825,472|2ed431c1e2924d7f8c0e2b785d8f3a55a84b9cdda649b0e7a82392636244ec1d|
| Official DeepFilterNet 0.5.6 Windows executable |26,912,256|75e11fa16445f560cb6b021521ddb89e89270d13b83089705d98776f58fd7915|

Linux RNNoise provider archive entries/checksums are pinned in `audio_pipeline/native_assets.py`; library loading/inference is still pending Linux execution. The [official DFN 0.5.6 release API](https://api.github.com/repos/Rikorose/DeepFilterNet/releases/tags/v0.5.6) returned null digests. Linux DF fetch now requires an independently trusted expected checksum and fails before download without it. A computed self-hash is not called upstream verification.

## Resampling and architectural result

`experiments.json` records frequency response,4600/6000/10000 Hz alias probes, group delay, sample count, partition equivalence, isolated roundtrip distortion and active RMS.121 taps retain 43.64 dB least stopband attenuation from 4.6 kHz and only 0.053 dB worst passband loss through 3.4 kHz.61/37 taps fall to 16.75/11.48 dB stopband rejection, with 1.37/2.70 dB passband loss. Minimum phase keeps magnitude rejection but varies each-leg delay from 0.201 to 0.519 ms over tested telephone frequencies; after a diagnostic common correlation shift, roundtripSNR is 19.11 dB versus 47.54 dB baseline. All isolated candidates preserve emitted count and have zero chunk-partition difference. Their diagnostic shift is not live latency acceptance.

The current 20 ms model+10 ms frame accumulation already reaches the strict 30 ms boundary before filters/compute. Even an ideal zero-delay converter cannot provide the required headroom. Reject marginal quality/alignment changes; retain 121 tap linear phase and 2.5 ms combined delay. Mentor recommendation: an explicitly licensed 8 kHz/16 kHz causal architecture with materially less lookahead/window delay and <=5 ms native frames, followed by actual paced validation on the Linux server. Fine-tuning alone does not change this budget.

## Speech, datasets and optional ASR

Public audio remains three [FSDDv 1.0.10](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/v1.0.10) Jackson digit recordings 0/1/2 and labeled derivatives, licensedCC BY-SA 4.0. Attribution, hashes, concatenation/noise/enhancement modifications and share-alike terms remain in sample manifests/notices. No public license is inferred for future consented data. Private/official clips were neither searched nor accessed.

Bounded [FLEURS publisher](https://huggingface.co/datasets/google/fleurs) sample-row requests for `sw_ke`/`en_us` each returned HTTP 404 in this phase (Phase 2 failures remain separately recorded). No dataset archive was fetched. No suitable mixed-language recording was obtained. Representative Swahili/mixed/full-sentence preservation and WER remain pending.

[Systran's converted Whisper tiny card](https://huggingface.co/Systran/faster-whisper-tiny) statesMIT and listsSwahili. Metadata lists model.bin 75,538,270 bytes, tokenizer 2,203,239 bytes, vocabulary 459,861 bytes, config 2,249 bytes (about 78.2 MB combined). [Runtime requirements](https://github.com/SYSTRAN/faster-whisper/blob/master/requirements.txt) includeCTranslate 2, tokenizers, ONNXRuntime, PyAV and HuggingFaceHub. No existing ASR asset was present in the project's known model folder. Actual CPU memory, installation compatibility and inference were not established. With representative transcribed speech unavailable, those runtime/model downloads were not justified. Keep the local-files-only interface; do not claim ASR or multilingual WER passed.

Quiet proxy experiment: DFN wet 0.8 active clean RMS change-5.465 dB at gain 0.1 improves to-3.372 dB at wet 0.5. Noise-only RMS suppression simultaneously falls 14.472→6.513 dB. RNNoise wet 0.8 remains-0.132 dB on this proxy. These are English digits reduced in amplitude, not naturally soft or multilingual speech, and not proof of preserved words. The explicit CLI `--wet` setting is available for later consented development review; defaults stay unchanged.
