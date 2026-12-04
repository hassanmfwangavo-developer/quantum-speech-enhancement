## Final focused CPU pass — December 4, 2026

Retained only a float32 grouped-convolution matrix kernel. The predeclared 10.7625-second full-stream confirmation improved 2.249× → 2.361× (4.99% geometric paired gain), with all three pairs improving. Short-fixture results were mixed and are preserved; this is not an unconditional gain. **5× remains unmet.** New short-fixture maxima are 49.676 ms controlled and 84.855 ms paced; supplier algorithmic latency remains 40 ms and under 30 ms fails. Original weights, lookahead, all 25 starting commits and all 145 existing tests are preserved. Final suite: **155 passed**.

Preallocated ring/input/state and copy-elision trials were rejected after a negative isolated ablation. Native waveform error remains below 8e-9; 60-second output was byte-identical to baseline with fixed state and flat sampled RSS. Real localhost API/CLI and offline public-digit streaming ASR checks passed. The Run B and frozen sim_v1/dev workflows are prepared, but actual Run B/data/production-ASR/representative acceptance remain pending. Five official QI clips were not accessed. Full measurements and every repeat are in the latest CPU performance report; earlier results below are historical.

[Full CPU report](reports/CPU_PERFORMANCE_OPTIMIZATION_REPORT.md).

<!-- CPU_PERFORMANCE_PASS_END -->

# Developer presentation guide — December 8, 2026

Prepared December 4 from actual local evidence. Gloria owns the Python audio
pipeline, streaming adapter, CPU validation and integration handoff. Claverfred
owns training, Run B and ONNX export; Hassani owns the dashboard; Wilson owns
startup ASR, evaluation policy, data access and adoption decisions.

## Thirty-second opening

“Our component enhances telephone audio before recognition, locally on a CPU.
The current ft_v1 model now runs as a genuine continuous stream: it retains
resampling, spectral, recurrent and deep-filter state across 10 ms caller chunks.
The original model is unchanged, all 145 tests pass, and the interface can accept
a compatible future low-lookahead checkpoint. Current measured performance still
misses the 30 ms and 5× streaming targets. We are presenting a working integration
prototype with measured limits, not final acceptance.”

## Eight-minute sequence

| Time | Show | Explain |
|---|---|---|
| 0:00–0:45 | Problem and component boundary | Enhancement returns audio; downstream ASR returns words. No speech is invented or recovered from missing packets. |
| 0:45–2:00 | State table in `docs/STATEFUL_STREAMING_GUIDE.md` | One session per call: FIR phase, STFT overlap, three GRUs, temporal convolutions, normalization and five-frame spectrum history. |
| 2:00–3:00 | `scripts/stream_pcm_demo.py` on the public fixture | 80 telephone samples per call; empty startup returns are valid; flush returns the exact remaining duration. |
| 3:00–4:00 | Native equivalence JSON and test XML | Actual CPU checkpoint inference, native waveform error below 8×10⁻⁹, chunk/reset/isolation/EOS checks, 145 tests passed. |
| 4:00–5:15 | Latency report and every repeat maximum | Supplier 40 ms remains. Pipeline structural estimate 42.5 ms before compute. Dedicated maxima 47.360/52.945 ms; separate benchmark outlier 62.772 ms. |
| 5:15–6:15 | WER comparison table | Eight public FLEURS clips, only four heldout utterances/39 words. Modern RNNoise 10% relative gain; ft_v1 file 0%; target 20% unmet. |
| 6:15–7:15 | REST readiness and checkpoint interface | Python PCM streaming works; REST file enhancement uses it internally. Future compatible checkpoint uses the same profile/model path. |
| 7:15–8:00 | Blockers and owners | `sim_v1/dev` access, Wilson's clarifications, supplier Run B/ONNX vectors, representative review and rights. QI final clips stay locked. |

## Rehearsal commands

Run from the project directory with approved assets already provisioned. Avoid
downloads, package installation, training and official evaluation on stage.

```powershell
$py = 'work/model-optimization/venv/Scripts/python.exe'
& $py scripts/stream_pcm_demo.py --input samples/development_noisy.wav --output work/model-optimization/presentation-stream.wav
& $py scripts/verify_stateful_native.py
& $py -m pytest tests tests_rescue tests_optimization -q
& $py -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

The fast file-fed demo shows the API and state, not live latency. Present saved
`reports/model_optimization/streaming_verification.json` and the causal CSV for
timing. A new benchmark produces new finite evidence and may show scheduler
outliers. Keep all results rather than replacing an unfavorable run.

For REST, open `/docs`, check `/api/models`, upload the same public WAV to
`/api/audio/enhance?model=deepfilter_ft_v1_streaming&wet=0.8`, and show model name,
`streaming=true`, `fallback=false`, exact duration and development-only flags.
Keep modern RNNoise as default. Actual local HTTP and CLI returned byte-identical
8 kHz mono PCM16 output. REST accepts complete files and uses the stream engine
internally; there is no live WebSocket, telephone gateway or device transport.
The incremental API is Python's `StreamingSession`.

## Explain the optimization and limits

The correct eager implementation reached 1.177× full-stream throughput. Profiling
found overhead from tiny grouped convolutions. Vectorized float32 grouped
convolution/linear operations plus a pure explicit-state TorchScript step raised
the full pipeline to 2.603×. A separate native-frame reproduction measured 2.555× (eager 1.066×).
The 30-second stream processed in 10.718 seconds excluding load/flush and retained
fixed state shapes, with sampled RSS around 351 MB. Those scopes differ. The
full stream still misses 5×. No quantization, checkpoint editing, training or
ONNX export occurred.

The supplier's preloaded whole-file model measured 17.448×. A cached isolated
file worker measured 16.071× warm, but 5.684 seconds cold startup for a 2.691-second
fixture. Those rates do not establish stateful live-stream performance. Each
independent file resets its model/DSP state; cached weights alone are not streaming.

## Questions and precise answers

**Why does 30 ms waveform alignment not reduce the supplier's 40 ms latency?**
The ring accounts for delayed waveform samples. Live output must also wait for
frame collection and future features. Supplier algorithmic latency remains
40 ms; FIRs and execution add more. Trimming a saved file does not make samples
available earlier.

**Does a zero-lookahead configuration solve quality?** A config-only LA0 copy
verified the common API, but diagnostic signal/WER results worsened. It is not
Claverfred's trained Run B. Wait for his immutable checkpoint, configuration and
sequential state vectors, then validate on development data.

**Does high Swahili Whisper WER change acceptance?** No. Claverfred's approximately
87% clean result is supplier-reported. Our tiny diagnostic uses a pinned local
recognizer. Quantum's production ASR and comparator are unresolved. Preserve the
original 20% reduction and all other acceptance requirements.

**Which model is best?** Modern RNNoise had the best observed tiny heldout WER:
46.154% versus raw 51.282%, a 10% relative reduction. That is preliminary, not a
representative or official selection. Current ft_v1 streaming is the integration
development candidate, not an accepted quality replacement. Its representative
streaming WER is pending; file-diagnostic scores are not transferred to it.

**Can we use the five final clips now?** No. Optimize on `sim_v1/dev`, then freeze
model/configuration/code/ASR and evaluate the selected final candidate on QI once.
No final QI evaluation was run by this task.

**Is it production-ready?** Local Python, CLI and REST work. Production ASR and
telephone transport, Linux/load, representative speech, rights and acceptance
remain pending. No remote Git push or outside coordination message was sent.

## Handoff

Keep the experimental branch and delivery manifest with the reports/source
archive. Restore model binaries separately in ignored storage and verify hashes.
Use `docs/STATEFUL_STREAMING_GUIDE.md` for the future checkpoint manifest and
explicit state contract. Coordinate Claverfred's Run B/ONNX work through the
team's normal process; no duplicate export was started. Wilson must resolve
ASR, baseline and latency scope. Keep development and final evaluation separate.
