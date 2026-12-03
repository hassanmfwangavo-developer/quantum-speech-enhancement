# Handover: fine-tuned DeepFilterNet3 (`ft_v1`) for the pipeline

From: Claverfred (Model Training) · To: Gloria (Pipeline/Integration) · 3 Dec 2026

## What it is
DeepFilterNet3 fine-tuned on simulated 8 kHz phone calls (Common Voice Swahili + English,
MUSAN/DNS noise, room echo, G.711 and AMR-NB codecs, packet loss). It is the same architecture
as off-the-shelf DeepFilterNet3, so only the model folder and one setting change, not the code.

## The files (shared on Google Drive, never in GitHub)
```
ft_v1/
  config.ini
  checkpoints/model_126.ckpt.best     # best epoch; 8.4 MB in total
```

## How to use it
```python
from training.finetune import df_compat              # noqa: F401  must come before any `df` import
from training.finetune.dfwrap import load, enhance_8k

model, st, info = load("path/to/ft_v1")              # load() with no folder = off-the-shelf DF3
out_8k = enhance_8k(model, st, audio_8k, atten_lim_db=10)
```
- **`atten_lim_db=10` is required.** Without it, the model suppresses too much and hurts ASR.
- Input: float32 mono at 8 kHz (int16 / 32768). Output: same rate, **same length**.
- Inside: 8 kHz → `resample_poly` ×6 → 48 kHz → DF3 → ÷6 → 8 kHz.
- `enhance_8k` runs on the model's device; keep it on CPU (`model.to("cpu")`).

## Numbers
| | value |
|---|---|
| Parameters | 2.14 M |
| Speed (1 CPU thread) | RTF 0.03–0.07, about 15–30× faster than real time |
| Added latency | **40 ms** (algorithmic; output lag measured 0 ms) |
| Hardware | CPU only, offline |

## Where to put it in the call flow (important)
On both the dev set and the QI test clips, **no enhancer made the ASR more accurate than raw
audio**. Compared with off-the-shelf DF3, ft_v1 is clearly better (QI test WER 88.0 → 79.1),
but raw audio gave 74.6.
- **ASR input: raw audio.**
- **Enhanced audio (ft_v1, atten 10): for what people hear**: agents, recordings, playback.
- If the design must enhance before the ASR, use ft_v1+atten10, never off-the-shelf DF3.

## Not ready yet
| item | status |
|---|---|
| ONNX export + numerical match | Phase 6 (5–6 Dec) |
| Streaming (chunk-by-chunk) use | `enhance_8k` takes a whole clip; live calls need per-chunk calls that keep model state. Chunk size to agree. |
| 20 ms version (lookahead 0) | about 1 h of GPU + a dev check; only if the 30 ms target covers the model alone |
