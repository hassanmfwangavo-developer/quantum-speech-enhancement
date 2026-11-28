# Gloria's three-minute demonstration

This is a local comparison kit, not Hassani's dashboard. Audio is referenced once from existing licensed public samples: [original noisy](../../samples/development_noisy.wav), [RNNoise](../../samples/phase2_rnnoise.wav), [DeepFilterNet](../../samples/phase2_deepfilter.wav). All are 8 kHz mono PCM16 and 2.690625 s. RNNoise final output is unchanged from Phase 2; no need to duplicate audio. [Preview](comparison.html) embeds actual captured waveform/spectrogram data and links these audio files. Open it locally; no framework/server/network is needed. Samples are three English digits with synthetic noise, not a multilingual or customer-call demonstration. See sample manifests forCC BY-SA 4.0 attribution and modification notices.

0:00–0:30: explain noise before the startup's existing recognizer; play original. No speech recognition is being demonstrated.

0:30–1:15: play RNNoise, then DFN; show actual waveform/spectrogram. Explain 8 kHz/PCM16 input/output, persistent streaming state, level/quality tradeoff and the file-only DFN adapter. RNNoise selection is provisional pending weight rights and representative speech.

1:15–2:00: run `models`, enhance a local sample, validate its WAV and show recorded final one-core 7.562 x file /7.650 x streaming. The finite paced 10 ms maximum was 46.097 ms, so strict 30 ms failed. Avoid running the full benchmark during a timed presentation; open the stored report.

2:00–2:35: show Swagger health/inventory, upload/enhance, download audio and inspect metrics. Real HTTP captures are under `handoff/frontend/verified/`; expired IDs must be regenerated.

2:35–3:00: show 106 passing tests, the handoff directories, the recording kit and pending official/model/Linux/license decisions. State that no customer data, cloud inference or paid service was used.

## Exact Windows commands

Use two PowerShell terminals for the API demo. From a fresh terminal:

```powershell
Set-Location -LiteralPath 'C:\Users\Public\classtasks\quantum-speech-enhancement'
git status --short
git log -5 --oneline
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:RAYON_NUM_THREADS='1'
.\.venv\Scripts\python.exe cli.py models
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe cli.py enhance --input samples/development_noisy.wav --output work/demo/rnnoise.wav --model rnnoise
.\.venv\Scripts\python.exe cli.py enhance --input samples/development_noisy.wav --output work/demo/deepfilter.wav --model deepfilter
.\.venv\Scripts\python.exe cli.py validate --input work/demo/rnnoise.wav
(New-Object System.Media.SoundPlayer((Resolve-Path 'samples/development_noisy.wav').Path)).PlaySync()
(New-Object System.Media.SoundPlayer((Resolve-Path 'work/demo/rnnoise.wav').Path)).PlaySync()
(New-Object System.Media.SoundPlayer((Resolve-Path 'work/demo/deepfilter.wav').Path)).PlaySync()
.\.venv\Scripts\python.exe cli.py benchmark --input samples/development_noisy.wav --model rnnoise --report work/demo/benchmark --repeats 1
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

In terminal 2, after changing to the same project:

```powershell
Start-Process 'http://127.0.0.1:8000/docs' -WindowStyle Hidden
Invoke-RestMethod 'http://127.0.0.1:8000/api/health'
.\.venv\Scripts\python.exe scripts/verify_http_handoff.py --base-url http://127.0.0.1:8000 --output-dir work/demo/http
Start-Process (Resolve-Path 'handoff/demo/comparison.html').Path -WindowStyle Hidden
```

Stop the API with **Ctrl+C in terminal 1**. Do not indiscriminately terminate all Python processes. Playback opens no third-party service; if the host has no audio device, audio playback remains a presenter check, not a claimed automated listening result. Browser/physical speaker operation was not exercised by the command harness.

Expected results based on actual execution: `models` reports RNNoise and DFN ready/neural, ONNX unavailable until supplied; enhancement metadata has `status:ok`, `fallback:false`, input/output 21525 samples and 8 kHz 16 bitmono. Tests report 106 passed,0 failed/errors/skipped and two deprecation warnings. HTTP smoke observed 14 captured cases, both engines and concurrent statuses[429,200,429,429] (ordering can vary). Reported throughput/service times are measurements and will vary. [verification.json](../../reports/final/verification.json), [regression.txt](../../reports/final/regression.txt), [actual responses](../frontend/verified/) and [benchmark](../../reports/FINAL_BENCHMARK_REPORT.md) are the execution evidence; do not turn sample IDs or times into golden constants.

Troubleshooting: missing `.venv`/packages→authorized local setup or offline wheelhouse; model unready→check ignored asset/hash and architecture; 422→strict WAV format/query constraints; 429→retry after current job; 404→regenerate expired result; 503→missing initialization; 504→deadline then wait for actual worker completion. No CORS wildcard and no public host binding. On Linux, use the deployment guide and report actual results rather than assuming Windows parity.

Mentor discussion: architectural latency requires a different causal budget; preserve soft words before optimizing signal scores; rights of a specific weight artifact differ from source-code rights; throughput is not latency; official evaluation must remain independent. Present [the acceptance matrix](../../reports/FINAL_ACCEPTANCE_REPORT.md), including unmet targets.
