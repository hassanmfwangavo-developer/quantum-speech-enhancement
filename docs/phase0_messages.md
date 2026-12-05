# Phase 0 — messages to send (copy into WhatsApp)

## To Wilson Magesa

Hi Wilson, Claverfred here (model training). To build the training data and evaluation
correctly I need a few answers, ideally today:

1. **Codec:** Do calls reach your system as G.711 A-law, G.711 μ-law, or mostly AMR-NB from
   mobile networks? (Mobile callers are often AMR before reaching the SIP side.)
2. **Transcripts:** Do the 50 clips come with transcripts? Can your team mark the key
   details (names, numbers, places) in each transcript? (Needed for the business measure.)
3. **ASR model:** Which speech recognition model do you use? If we can run the same model
   offline, our WER numbers will match production. Otherwise we'll use faster-whisper.
4. **Local noise:** When can we get the local background noise recordings (markets, bus
   stands, roadsides)?
5. **30 ms target:** Does it mean processing time per chunk, or total added delay
   (end-to-end)? DeepFilterNet's built-in delay is ~40 ms by design; we can fine-tune a
   ~20 ms version if total delay is what matters.
6. **Test split:** Proposed rule: we pick the best model on synthetic data only, and run
   your clips as a locked final test once on 4 Dec. Optionally ~10 of your clips as a
   "dev" set and the rest locked. Do you agree?
7. **Budget:** Free resources only (Google Colab free tier), or is Colab Pro possible if
   training sessions keep getting cut off?

## To Gloria (interface contract)

Hi Gloria, proposing this contract between the training side and the pipeline:

- Model runs at **48 kHz** inside your chain: 8 kHz in → upsample to 48 kHz → DeepFilterNet
  → downsample to 8 kHz out. I'll train on exactly that chain, so please tell me which
  resampler you choose (`scipy.signal.resample_poly` or torchaudio) and I'll use the same.
- I deliver a **model directory** (`config.ini` + `checkpoints/`) loadable with
  `df.enhance.init_df(model_base_dir=...)`, plus an **ONNX export** later.
- Model choice is **config only** (e.g. `QSE_MODEL_DIR`); the default stays the off-the-shelf
  DeepFilterNet3, so the pipeline never depends on my fine-tuning being finished.
- I'll share `atten_lim_db` recommendations from the evaluation (e.g. 15 / 20 / none).
- Please share your latency measurement script so we measure the same way.
