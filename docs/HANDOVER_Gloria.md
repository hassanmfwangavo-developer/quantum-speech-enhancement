# Handover: fine-tuned DeepFilterNet3 for the pipeline

From: Claverfred (Model Training) · To: Gloria (Pipeline/Integration) · updated 4 Dec 2026

## What it is
DeepFilterNet3 fine-tuned on simulated 8 kHz phone calls (Common Voice Swahili + English,
MUSAN/DNS noise, room echo, G.711 and AMR-NB codecs, packet loss). It is the same architecture
as off-the-shelf DeepFilterNet3, so only the model folder and one setting change, not the code.

**Use `ft_v1_la0` (20 ms).** It replaces `ft_v1` (40 ms) from 3 Dec. It's a drop-in swap: same
code, only the folder path changes.

## The files (shared on Google Drive, never in GitHub)
```
ft_v1_la0/                            # USE THIS: 20 ms, best epoch 131
  config.ini                          # df_lookahead = 0, conv_lookahead = 0
  checkpoints/model_131.ckpt.best     # 8.4 MB in total
ft_v1/                                # previous version: 40 ms, epoch 126 (fallback only)
  config.ini
  checkpoints/model_126.ckpt.best
```

## How to use it
```python
from training.finetune import df_compat              # noqa: F401  must come before any `df` import
from training.finetune.dfwrap import load, enhance_8k

model, st, info = load("path/to/ft_v1_la0")          # load() with no folder = off-the-shelf DF3
out_8k = enhance_8k(model, st, audio_8k, atten_lim_db=10)
```
- **`atten_lim_db=10` is required.** Without it, the model suppresses too much and hurts ASR
  (dev WER +3 points).
- Input: float32 mono at 8 kHz (int16 / 32768). Output: same rate, **same length**.
- Inside: 8 kHz → `resample_poly` ×6 → 48 kHz → DF3 → ÷6 → 8 kHz.
- `enhance_8k` runs on the model's device; keep it on CPU (`model.to("cpu")`).
- Check: `info["algorithmic_latency_ms"]` must be 20.0. If it's 40.0, you loaded the old folder.

## ONNX version (recommended for the pipeline: no torch)
```
onnx/ft_v1_la0/
  model.onnx      # the network, 8.7 MB
  config.ini      # STFT / feature settings, read by the runtime
  export.json     # source checkpoint (model_131), sha256, parity check result
```
```python
from training.finetune.onnx_enhance import OnnxEnhancer   # numpy, scipy, onnxruntime, deepfilterlib

enh = OnnxEnhancer("path/to/onnx/ft_v1_la0", threads=1)
out_8k = enh.enhance_8k(audio_8k, atten_lim_db=10)       # same input/output as enhance_8k above
assert enh.latency_ms == 20.0
```
- Same output as the PyTorch model (max difference 9e-8), and faster: RTF 0.020 on 1 thread.
- Install: `pip install onnxruntime deepfilterlib numpy scipy`. No torch or DeepFilterNet needed.
- `onnx_enhance.py` is one standalone file; you can copy it into the pipeline repo.

## Numbers
| | ft_v1_la0 + atten10 |
|---|---|
| Parameters | 2.14 M |
| Speed (1 CPU thread) | RTF 0.03–0.06, about 15–30× faster than real time |
| Added latency | **20 ms** (algorithmic; output lag measured 0 ms) |
| Hardware | CPU only, offline |
| QI test clips (large-v3) | WER 75.1 (raw 74.6, off-the-shelf DF3 88.0); CER 42.0 (raw 47.7) |
| Dev, 300 clips (Whisper small) | WER 73.3 (raw 73.1); clean-speech safety +0.26 pp (limit 1 pp) |

## Where to put it in the call flow (important)
On both the dev set and the QI test clips, no enhancer clearly made the ASR more accurate than
raw audio. The 20 ms model is level with raw on WER and better on CER, but with 5 QI clips that
is within noise.
- **ASR input: raw audio.**
- **Enhanced audio (ft_v1_la0, atten 10): for what people hear**: agents, recordings, playback.
- If the design must enhance before the ASR, use ft_v1_la0+atten10, never off-the-shelf DF3.
- The ≥20% WER cut can't come from the enhancer: Whisper itself is the limit on Swahili
  (about 87% WER even on clean Swahili). Reaching it needs a better ASR (under discussion with Wilson).

## Not ready yet
| item | status |
|---|---|
| ONNX export + numerical match | **done 4 Dec** (see above) |
| Streaming (chunk-by-chunk) use | `enhance_8k` takes a whole clip; live calls need per-chunk calls that keep model state. Chunk size to agree. |
