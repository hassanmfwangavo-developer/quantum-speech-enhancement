# Architecture after Phase 2

The core audio package is independent of FastAPI. One pipeline holds immutable configuration/factory behavior; every caller session owns independent model state, FIR history/phase, preprocessing state, partial-frame buffer, dry-delay ring, counters and bounded recent telemetry.

```mermaid
flowchart LR
 A[WAV / array / PCM bytes] --> B[Bounded validation]
 B --> C[Fixed gain and persistent high-pass]
 C --> D[Causal stateful polyphase FIR]
 D --> E[Frame buffer + caller-owned neural state]
 E --> F[Delay-aligned wet/dry safeguard]
 F --> G[Antialias polyphase FIR + PCM safety]
 G --> H[8 kHz mono int16 before existing ASR]
```

`ingestion.py` uses standard-library WAV processing, strict telephone mode and optional 8/16/48 kHz integer-PCM conversion. It validates format/header/duration/size before loading sample data, and rejects unsupported rates/channels, empty/corrupt/truncated/nonfinite audio. Silence/clipping are warnings rather than automatic rejection. `preprocessing.py` retains gentle filter state and fixed gain; it does not independently normalize caller chunks.

Offline resampling uses SciPy `resample_poly`. Streaming `upfirdn` polyphase processing retains finite input history and decimation phase, avoiding explicit high-rate zero insertion/full lfilter execution. It keeps the original Kaiser cutoff/design/length, with float32 coefficient/arithmetic rounding verified against the original causal FIR. No shorter FIR was adopted. Upsampling does not restore lost telephone frequencies.

RNNoise native inference is loaded from hash-pinned local storage; only the native provider asset is needed. The adapter reuses input/output buffers and ctypes pointers but returns owned output arrays. Model state is allocated once per caller, never reset for each chunk. Native audio is 48 kHz/480-sample frames with 960-sample waveform delay for the verified binary. The dry path uses the same delay. At EOS, finite zeros drain preprocessing/FIR/model context and output is trimmed to exactly the received sample count.

File/upload `max_seconds` remains a validation limit. Streaming has separate `stream_max_seconds=None` by default, or an explicit positive lifetime policy. Buffers remain bounded by configured chunk/frame size, FIR history and declared delay; timing history defaults to 1024 recent values (maximum configurable 10000), warnings to 16 messages/500 characters each. Reset destroys old model state and clears all session state; close abandons buffered tail. DSP fallback reset now restores its own smoothing level.

Initialization/runtime failure can activate explicit passthrough in fail-safe mode. Runtime transition applies a bounded gain envelope to the correctly aligned current dry signal instead of repeating old speech. No missing content is generated and fallback is not labeled enhanced. Objective transition tests use injected engines; representative listening is pending.

DeepFilterNet uses its official CPU file executable with local embedded model, zero-tail padding and delay compensation. Cancellation/deadlines kill/reap only the owned subprocess before temporary-file cleanup. Future ONNX models use the strict single-file waveform/state/hash contract and CPU provider; spectral models require an explicit feature adapter. No training/fine-tuning/export occurs.

API admission bounds requests/uploads before body buffering. A single job manager sends cooperative cancellation/deadlines to worker processing and retains its slot until actual worker completion. Serialized audio+JSON result storage has item/byte/TTL limits. Readiness probes execute actual local inference and are cached, distinct from service health and licensing/adoption readiness. The local scripts bind 127.0.0.1 with one worker and single-thread native/BLAS settings.

Latency accounting separates fixed waveform/FIR delay, chunk/frame acquisition, measured adapter compute, actual output return and API transport. See `LATENCY_METHODOLOGY.md`; structural/P95 estimates are not hard real-time guarantees. Remaining limitations, ownership/privacy boundaries and team handoff are documented separately.
