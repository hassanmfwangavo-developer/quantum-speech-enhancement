## Final focused CPU pass — December 4, 2026

Retained only a float32 grouped-convolution matrix kernel. The predeclared 10.7625-second full-stream confirmation improved 2.249× → 2.361× (4.99% geometric paired gain), with all three pairs improving. Short-fixture results were mixed and are preserved; this is not an unconditional gain. **5× remains unmet.** New short-fixture maxima are 49.676 ms controlled and 84.855 ms paced; supplier algorithmic latency remains 40 ms and under 30 ms fails. Original weights, lookahead, all 25 starting commits and all 145 existing tests are preserved. Final suite: **155 passed**.

Preallocated ring/input/state and copy-elision trials were rejected after a negative isolated ablation. Native waveform error remains below 8e-9; 60-second output was byte-identical to baseline with fixed state and flat sampled RSS. Real localhost API/CLI and offline public-digit streaming ASR checks passed. The Run B and frozen sim_v1/dev workflows are prepared, but actual Run B/data/production-ASR/representative acceptance remain pending. Five official QI clips were not accessed. Full measurements and every repeat are in the latest CPU performance report; earlier results below are historical.

[Full CPU report](../reports/CPU_PERFORMANCE_OPTIMIZATION_REPORT.md).

<!-- CPU_PERFORMANCE_PASS_END -->

# Stateful ft_v1 integration — December 4, 2026

`deepfilter_ft_v1_streaming` implements actual incremental float32 CPU inference.
The original checkpoint and configuration remain unchanged. This is an explicit
development profile; `rnnoise` remains the default. See the latest
[latency report](../reports/LATENCY_VERIFICATION_REPORT.md) and
[acceptance report](../reports/MODEL_ACCEPTANCE_REPORT.md) before presenting it.

## Local runtime and assets

Use Python 3.11 and the isolated CPU environment at
`work/model-optimization/venv/Scripts/python.exe`. It currently reuses the pinned
main and ONNX runtime packages through local `.pth` entries; it is not portable.
For a new machine, create a fresh environment and install `requirements-dev.txt`
and `requirements-model-optimization.txt` into that environment. The latter pins
Windows AMD64 CPU-only PyTorch/torchaudio wheels. Linux wheels and execution need
separate platform verification. No administrator installation is required.

Obtain the approved original `models/ft_v1` assets separately; binaries are
excluded from Git and the handoff. Their expected SHA256 values are recorded in
`evaluation/supplier_model.py`. Restore the pinned supplier Git revision
`979f505426141ac60fca9138f305f91a63159237` locally, then run:

```powershell
$py = 'work/model-optimization/venv/Scripts/python.exe'
& $py scripts/prepare_supplier_experiment.py --make-variants
& $py scripts/verify_stateful_native.py
& $py -m pytest tests tests_rescue tests_optimization -q
& $py scripts/benchmark_supplier_stream.py
& $py scripts/verify_streaming_integration.py
```

The preparation script extracts only pinned supplier source and makes separate
ignored lookahead copies. It refuses to overwrite changed existing extracts or
unverified variants. It never fetches Git or modifies the original model.

## Public incremental interface

```python
from audio_pipeline import AudioPipeline, PipelineConfig

pipeline = AudioPipeline(PipelineConfig(
    model='deepfilter_ft_v1_streaming',
    max_chunk_samples=80,       # 10 ms of 8 kHz PCM
    fail_safe=False,
))
with pipeline.create_session() as session:
    for pcm_chunk in caller_chunks:  # mono little-endian signed PCM16 bytes
        output_pcm = session.process(pcm_chunk)
        send_to_recognizer(output_pcm)  # may be empty during initial buffering
    send_to_recognizer(session.flush())
    metrics = session.get_metadata()
```

Create one session per call and use it sequentially. Never share a session
between callers or invoke concurrent methods on it. `reset()` starts a clean
session; `flush()` pads and drains once, returns the remaining duration, and
closes the stream. A repeated flush returns empty bytes. Calls after closure
raise `SessionClosed`. The engine consumes one 480-sample native frame at a time;
it never enhances each caller chunk as a new file or replays accumulated audio.

## State and scheduling

| Component | Persistent state per session |
|---|---|
| Telephone preprocessing | High-pass filter history; fixed configured gain |
| 8→48 and 48→8 kHz FIRs | Fixed filter history and decimation phase |
| Native frame assembly | Fewer than one 480-sample frame |
| libDF STFT and synthesis | Analysis overlap and synthesis overlap-add; `reset=False` |
| Encoder input convolutions | Two ERB frames; two complex-feature frames |
| DF pathway convolution | Four frames, 64 channels, 96 bins |
| GRUs | Encoder 1×1×256; ERB decoder 2×1×256; DF decoder 2×1×256 |
| Feature normalization | 32 ERB means; 96 complex-magnitude means |
| Deep filtering | Five complex spectra, including the required future frames |
| Dry mixing and alignment | Fixed waveform-delay ring and initial discard count |

The current model uses two 10 ms feature lookahead frames and two-frame DF
lookahead. Normalization processes every incoming spectral frame; the neural
network starts when the required future frame exists. Each prediction targets
the spectrum two frames earlier. The five-tap complex filter uses target−2
through target+2. High-frequency bins use the predicted ERB mask. Attenuation
10 dB uses the original spectral dry mixture, followed by the existing pipeline
wet mix (default 0.8). Raw bypass is separate from attenuation 0/unrestricted.

EOS declares the bounded upstream FIR tail and partial frame, analyzes two STFT
padding hops, then supplies normalized-zero lookahead features as in the
official finite-file calculation. Native synthesis matches the unmodified batch
oracle within the measured tolerance. The causal telephone FIR frontend differs
from the supplier's offline zero-phase resampler; telephone output is tested for
partition invariance and exact duration rather than falsely claimed bitwise
equal to that offline resampling path.

## CPU optimization and transport

The default backend builds a pure one-frame TorchScript graph from the safely
loaded local tensors. All six temporal tensors are explicit graph inputs and
outputs. Immutable graphs are cached for at most two model/configuration/
attenuation identities; callers retain their own temporal state. Float32 grouped
convolution and grouped linear operations are vectorized to avoid tiny per-group
CPU dispatch. No weight file is edited, quantized, trained, or exported to ONNX.
The eager backend remains available directly for numerical comparisons.

Start the existing REST server using the isolated runtime:

```powershell
& work/model-optimization/venv/Scripts/python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

`GET /api/models` performs real inference probes. The new profile is accepted by
`POST /api/audio/enhance` and `/api/audio/benchmark`; multipart WAV contracts and
the RNNoise default remain compatible. REST accepts complete files and runs the
streaming pipeline internally. A live WebSocket, telephone gateway and audio
device transport are not implemented. The incremental PCM API is Python's
`StreamingSession`. Main-runtime use without PyTorch reports the new profile as
unavailable; it does not claim neural streaming through passthrough.

`deepfilter_ft_v1_experimental` remains an independent file-only profile. Its
private isolated worker caches weights across requests, resets states for each
file, restarts after exit, and is closed at service shutdown. Cached file weights
are not streaming state. Cold startup is reported separately from warm service.

## Future checkpoint and ONNX coordination

The same public profile accepts `model_path='models/experiments/<version>'`.
A new bundle supplies `config.ini`, its own checkpoint, and `streaming-model.json`:

```json
{
  "version": "supplier-run-b",
  "checkpoint": "checkpoints/model.ckpt",
  "checkpoint_sha256": "<actual 64-character SHA256>",
  "config_sha256": "<actual 64-character SHA256>"
}
```

The loader verifies contained paths, bounded files, hashes, restricted tensor
loading and a complete strict state dictionary. A compatible DF3 zero-lookahead
checkpoint uses the same API and derives its scheduling from configuration.
The existing untrained LA0 copy tested this interface only. It is not Run B or
an accepted low-latency model. Unsupported window, transpose-convolution or
conditional-inference contracts fail explicitly and need a verified adapter.

Claverfred owns GPU Run B and ONNX export. This change does not create an ONNX
artifact. Share `ExplicitStateStep`'s six state tensor layouts and sequential
oracle vectors as a coordination specification; keep STFT/FIR/normalization/DF
state in the owning adapter unless the supplier explicitly exports them too.
Require hash-pinned artifacts, sequential nonzero-state vectors and numerical
equivalence before using a future graph. No external coordination message has
been sent by this task.

## Final evaluation boundary

Use supplier `sim_v1/dev` for further optimization once its local path and
manifest are available. The metadata-only Drive searches found no accessible
matching folder; no dataset was downloaded. Keep the five QI final clips locked.
After configuration selection, freeze model/configuration/code/ASR identities
and evaluate the selected candidate on QI only once. Do not run an official
evaluation as a development probe. Wilson still needs to confirm the production
ASR, WER comparator and scope of the 30 ms requirement. Original thresholds stay
in force while alternative comparisons are reported separately.
