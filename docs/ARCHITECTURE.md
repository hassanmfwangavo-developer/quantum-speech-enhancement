# Architecture

The core package has no dependency on FastAPI. All inference is local CPU execution. One `AudioPipeline` is a reusable configuration/factory; every `StreamingSession` owns its own native denoiser state, causal resamplers, preprocessing filter, partial frame, and dry-path delay. Sessions are synchronous and must not be shared by concurrent callers.

```mermaid
flowchart LR
 A[PCM WAV / array / PCM bytes] --> B[Bounded ingestion and validation]
 B --> C[Fixed gain and gentle persistent high-pass]
 C --> D[Stateful FIR resampler]
 D --> E[Frame buffer]
 E --> F[Local neural denoiser]
 E --> G[Delay aligned original signal]
 F --> H[Conservative wet/dry mix]
 G --> H
 H --> I[Stateful antialias FIR and output clipping guard]
 I --> J[8 kHz mono int16]
```

`ingestion.py` validates headers and declared sizes before reading sample data. Strict mode accepts 8 kHz mono 16-bit PCM WAV, int16 PCM bytes, or normalized mono arrays. Conversion mode permits 8/16/48 kHz, mono/stereo integer PCM WAV at 8/16/24/32 bits. Compressed, float-format WAV and other rates are rejected. Array conversion accepts int16 or normalized floats. WAV reading uses the standard library.

`resampling.py` uses SciPy `resample_poly` for offline conversion. Streaming uses the equivalent Kaiser FIR with `lfilter` and persistent filter/decimation phase state. The supported ratios have at most 6x interpolation. FIR length is `20*max(up,down)+1`, group delay is 1.25 ms for each 8↔48 kHz leg. Causal state is essential: filtering each caller chunk independently would introduce boundary artifacts. Upsampling does not recover lost telephone frequencies.

`streaming.py` buffers fewer than one native frame after each call. The maximum accepted chunk is 8000 telephone samples, default session duration is 60 s (configurable up to 600 s), native state and filter memory are bounded, and timing history is capped at 10,000 entries. For interactive use deliver 80 samples / 160 bytes every 10 ms. Larger chunks add caller batching delay beyond the reported 10 ms benchmark assumption.

At end of stream, `flush()` supplies finite zero padding to drain FIRs, model lookahead and overlap. It removes the declared leading signal delay, returns exactly the original sample count across all outputs, then closes the native state. No independent gain normalization occurs per chunk. `reset()` closes and creates fresh state. `close()` abandons any buffered tail. Use a context manager for deterministic cleanup.

RNNoise 0.4.6 is loaded through the official native ABI packaged by pyrnnoise, avoiding its unrelated audio/plotting dependencies. It uses 480 samples at 48 kHz. The adapter declares 960 samples / 20 ms waveform delay based on analysis/synthesis overlap and `delayed_X` lookahead. Binary-specific correlation checks are included in verification. Custom libraries require revalidation of this delay contract.

The optional official DeepFilterNet executable adapter supports whole files. It launches a bounded subprocess with one Rayon thread and `-D` delay compensation, resamples around 48 kHz inference, and verifies duration. Startup/model loading and WAV I/O are included in its timing. It does not satisfy the streaming interface and is never silently routed through the RNNoise stream.

The ONNX adapter accepts a supplier waveform/state manifest, uses CPUExecutionProvider with one intra/inter-op thread, and returns recurrent state between frames. No actual exported enhancement model has been supplied or verified. Spectral models need an explicit feature/STFT adapter; they cannot be dropped into the waveform contract.

Fixed signal delay, acquisition/frame accumulation and measured compute are reported separately. The conservative RNNoise bound is 20 ms model + 2.5 ms resampling + up to 10 ms accumulation, before compute. Compensation aligns saved audio; it does not eliminate real-time waiting. Device, OS scheduling, request transport and network delay are outside the CPU benchmark. No guaranteed sub-30 ms result is claimed.

If initialization or inference fails and `fail_safe=True`, metadata explicitly records passthrough fallback. At runtime the dry path retains the original model delay, preserving ordering and alignment. The optional DSP gate is marked non-neural and requires explicit selection. Output is finite and clipped safely to PCM range. This pipeline has no reference-based acoustic echo cancellation or missing-word reconstruction.

The API serializes expensive inference through one async semaphore and offloads it to a worker thread. It rejects oversized request bodies and files, ignores uploaded filenames, and immediately closes framework upload spools (which may use temporary disk files above the framework's memory threshold). Results remain in memory: at most eight results/12 MB of audio plus bounded metadata, with a ten-minute TTL, cleared on shutdown. This is a localhost prototype, not a multi-user production service.
