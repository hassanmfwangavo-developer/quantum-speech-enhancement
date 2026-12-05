# Plan — Claverfred Mhidze, Model Training & Fine-Tuning Lead

Team: Quantum Intelligence (Tanzania IndabaX 2026, Challenge track)
Written: Mon 30 Nov 2026 · Event: Tue 8 Dec 2026 (Dar es Salaam)

## Assigned task (form C5, D1, D3, G3; setup guide §1)

1. Build the simulated telephone training set: Common Voice Swahili + English speech,
   mixed with MUSAN, DNS Challenge and local Tanzanian noise, passed through 8 kHz
   telephone simulation (codecs, packet loss).
2. Fine-tune the pre-trained DeepFilterNet (Colab GPU for training; CPU-only at runtime).
3. Compare fine-tuned vs off-the-shelf; the fine-tuned model replaces it **only if clearly better**.
4. Export the model (ONNX) and hand it over to Gloria's pipeline.

Key dates: **Wed 2 Dec** first comparison (mid-point) · **Fri 4 Dec** final comparison and
go/no-go · **Tue 8 Dec** demo.

Hard rules: no customer recordings in GitHub; final test data is never used for training
or for choosing the best model.

## Three issues to resolve first

1. **Contradiction between form and guide.** The form selects the model on the held-out QI
   clips; the guide forbids using test data for model selection.
   *Resolution:* select checkpoints on a synthetic dev set (unseen speakers + unseen noise).
   Lock the QI clips as the final test, run once on 4 Dec. Optionally (with Wilson's
   agreement) reserve ~10 QI clips as a "real-world dev" set.
2. **DeepFilterNet latency vs 30 ms.** DeepFilterNet3's algorithmic latency is about 40 ms
   (20 ms window + ~20 ms lookahead), independent of CPU speed. Ask Wilson whether 30 ms is
   processing time or end-to-end. If end-to-end, **fine-tune with `df_lookahead = 0` and
   `conv_lookahead = 0`** (≈20 ms). This may be the strongest reason to fine-tune.
   *(Verify the parameter names in the DeepFilterNet source.)*
3. **DeepFilterNet's own training pipeline does not fit telephone simulation.** It mixes
   speech and noise on the fly in Rust and has no codec hook; it is also hard to build on
   Windows.
   *Recommendation:* pre-generate (noisy, clean) pairs at 8 kHz ourselves; write a small
   PyTorch fine-tuning loop that loads DeepFilterNet3 weights and reuses its features and
   losses; train exactly on the deployment chain 8 kHz → 48 kHz → DF → 8 kHz; compute the
   loss on the 8 kHz output.

## Result — Run B (20 ms) on dev and QI, Fri 4 Dec

**Run B (`ft_v1_la0`, lookahead 0, 20 ms):** 15 epochs, lr 3e-4, Colab T4, 53 min. Patience was
raised to 15 so that early epochs that still lag can't stop training (with the old patience of 4
it would have stopped at epoch 130 and missed the best one). Output lag was 0 ms from the first
epoch on. Best checkpoint: epoch 131.

**Dev** (300 clips, Whisper small on GPU, `results/dev_ft_v1_la0` on Drive):

| system | latency | noisy WER | clean WER (safety) | hallucinated clips | PESQ-NB | STOI | SI-SDR |
|---|---|---|---|---|---|---|---|
| raw | 0 | 73.1 | 57.2 | 1 | 1.95 | 0.726 | 5.1 |
| ft_v1 + atten10 | 40 ms | 73.0 | 57.1 (−0.07 pp) | 3 | 2.20 | 0.768 | 8.9 |
| ft_v1_la0 (no limit) | 20 ms | 76.4 | 58.1 (+0.88 pp) | 3 | 2.44 | 0.767 | 8.6 |
| **ft_v1_la0 + atten10** | **20 ms** | **73.3** | **57.5 (+0.26 pp)** | **0** | 2.14 | 0.757 | 7.9 |

The locked dev gate for the QI test (0 ms lag, safety ≤ 1 pp, WER within 1 pp of ft_v1+atten10)
passed: lag 0 ms, +0.26 pp, +0.3 pp.

**QI test, run once** (4 Dec, 14:26; same settings as 3 Dec: large-v3, `sw`, `--private`, local
CPU; raw and ft_v1 reproduced exactly):

| system | WER % | CER % | hallucinated clips | RTF (1 thread) | effective latency |
|---|---|---|---|---|---|
| raw | 74.6 | 47.7 | 0 | 0 | 0 ms |
| df3 (3 Dec run) | 88.0 | 61.4 | 0 | 0.032 | 40 ms |
| ft_v1 + atten10 | 79.1 | 48.0 | 0 | 0.032 | 40 ms |
| **ft_v1_la0 + atten10** | **75.1** | **42.0** | 0 | 0.031 | **20 ms** |

**Decision (locked rule):** compared with df3, WER is lower (88.0 → 75.1, −15% relative; CER
61.4 → 42.0, −32%) and the safety check passed on dev. Within the 30 ms target.
**→ ft_v1_la0+atten10 replaces both df3 and ft_v1 as the model for the pipeline.**

Compared with raw: WER is level (+0.5 pp, about 2 words in 360) and CER is lower (47.7 → 42.0).
That is the first time an enhancer hasn't been worse than raw for ASR, but with 5 clips it is
within noise. **The recommendation stays: the ASR gets raw audio, and enhancement is for
listeners**, unless QI's production ASR tests better on enhanced audio. Part F status:
latency, speed and safety pass; the ≥20% WER cut fails (the ASR is the limit, not the noise).

## Result — locked QI test (run once, 3 Dec, 17:02)

Run exactly as locked (commit `abece83`): 5 QI phone clips from Wilson (8 kHz MP3, 4.8 min,
Swahili–English mixed). References: a Whisper-medium draft, corrected by hand while listening,
every clip marked reviewed. ASR: faster-whisper **large-v3**, language forced to `sw` (in the
draft step, auto-detection picked Yoruba and Italian). Run locally on CPU with `--private`
(aggregates only). No clean references, so no PESQ/STOI or safety check on these clips.

| system | WER % | CER % | hallucinated clips | RTF (1 thread) | effective latency |
|---|---|---|---|---|---|
| raw | **74.6** | **47.7** | 0 | 0 | 0 ms |
| df3 (current default) | 88.0 | 61.4 | 0 | 0.032 | 40 ms |
| **ft_v1 + atten 10 dB** | 79.1 | 48.0 | 0 | 0.032 | 40 ms |

**Decision (locked rule):** ft_v1+atten10 has lower WER than df3 (88.0 → 79.1, −10% relative;
CER 61.4 → 48.0, −22% relative). Its safety check passed on dev (−0.07 pp); it can't be
measured on QI clips. **→ Replace df3 with ft_v1+atten10 wherever the pipeline enhances.**

**Against raw (reported separately):** no enhancer beats raw for ASR; ft_v1+atten10 is +4.5 pp WER,
with CER about equal. This matches the dev results. **→ Recommendation: give the ASR the raw
audio; use enhancement for audio that people listen to.** The Part F targets of a ≥20% WER cut
and ≤30 ms latency are not met by any DeepFilterNet3 variant.

Caveats: only 5 clips (about 360 reference words; 1 word ≈ 0.3 pp). Large-v3 already has 75% WER
on raw audio, so the ASR, not the noise, is the main limit on transcription quality for these
calls; QI's production ASR may behave differently.

## Status update — Thu 3 Dec: Run A results on dev + locked plan for the QI test

**Run A (`ft_v1`, lookahead 2, 40 ms):** 10 epochs × 375 steps on a Colab T4, about 3.4 min per
epoch. The best checkpoint is epoch 126. Every epoch had 0 ms output lag. Training levelled off
after about epoch 122.

**Dev evaluation** (300 simulated pairs, faster-whisper small on GPU, capped WER,
`results/dev_ft_v1_atten` on Drive):

| system | noisy WER all / **en** / sw | clean WER all / **en** / sw | noisy PESQ-NB | noisy STOI | noisy SI-SDR | clean PESQ |
|---|---|---|---|---|---|---|
| raw | 73.1 / **38.5** / 94.1 | 57.2 / **7.6** / 87.3 | 1.95 | 0.726 | 5.1 | 4.55 |
| df3 (off-the-shelf) | 84.7 / **64.9** / 96.7 | 69.8 / **35.1** / 90.9 | 1.87 | 0.630 | 0.4 | 3.12 |
| ft_v1 | 76.6 / **45.7** / 95.3 | 57.7 / **8.8** / 87.5 | 2.62 | 0.790 | 10.0 | 4.20 |
| **ft_v1 + atten 10 dB** | 73.0 / **38.3** / 94.0 | 57.1 / **7.4** / 87.3 | 2.20 | 0.768 | 8.9 | 4.52 |
| ft_v1 + atten 15 dB | 74.0 / **40.3** / 94.4 | 56.9 / **7.2** / 87.1 | 2.32 | 0.779 | 9.7 | 4.47 |

Findings:
- **Whisper small can't measure Swahili:** 87% WER on *clean* Swahili, so Swahili WER doesn't
  respond to any enhancer. English is the reliable WER signal. The ≥20% WER target was
  unreachable here: even a perfect enhancer could gain at most about 22% overall.
- **Off-the-shelf DF3 damages telephone speech for ASR:** English noisy WER 38.5 → 64.9, and
  clean English 7.6 → 35.1.
- **Fine-tuning removed that damage.** With a 10 dB attenuation limit, the fine-tuned model is
  ASR-neutral against raw (English 38.3 vs 38.5; clean 7.4 vs 7.6) while clearly improving the
  audio (PESQ 1.95 → 2.20, STOI 0.726 → 0.768, SI-SDR 5.1 → 8.9 dB). Against df3 it reduces
  WER by 14% relative overall, and the clean-speech safety change goes from +12.6 pp to −0.07 pp.
- No enhancer lowers Whisper WER below raw. By SNR band, ft_v1+atten10 is about 1.5 points
  better than raw below 5 dB and about 1 point worse above 5 dB. That is within chance at
  roughly 75 clips per band.
- Every DF3 variant adds 40 ms effective latency, which fails the 30 ms target if it applies to
  the model alone. Run B (lookahead 0, 20 ms) is the only route; it is evaluated on dev before
  the QI test.

**QI test plan, locked 3 Dec before seeing any QI clip** (QI clips used once; no model
selection on them):
- Systems: `raw`, `df3` (current pipeline default), **`ft_v1` with atten 10 (primary
  candidate)**, plus `ft_v1_la0` with atten 10 only if Run B passes on dev (0 ms lag, safety
  pass, WER within 1 pp of ft_v1+atten10).
- ASR: QI's production ASR if Wilson provides it; otherwise faster-whisper **large-v3**.
- Reported: WER and CER per language, key-detail accuracy, clean-speech safety, PESQ/STOI if
  clean references exist, RTF, effective latency.
- Decision rule: replace `df3` with `ft_v1`+atten10 if its WER is lower than df3's **and** the
  safety check passes (≤ 1 pp). The comparison with raw is reported separately; if no enhancer
  beats raw for ASR, recommend that the ASR gets raw audio, with enhancement for human
  listening only.

## Status update — Tue 1 Dec (for the 2 Dec check-in)

**Phases 1–2 done on real data (Colab, CPU runtime).** Sections 0–3 of
`training/finetune/colab_finetune.ipynb` ran end to end:
- Downloaded (streamed and subsampled, provenance in `data/sources.csv`): Common Voice 27.0
  Swahili (target ~20,000 clips, CC0); English from CV 26.0 British English (target ~15,000
  clips, 7.5 GB; replaces the 95 GB general English set, which would take ~2 h at Colab speed);
  MUSAN noise + music, DNS5 noise (freesound_000, audioset_000; 35% hash sample), and
  OpenSLR RIRs.
- Data check gate (`training/data/report.py`): PASS. No speaker overlap between train and dev.
- Built `sim_v1`: 6,000 train / 300 dev simulated telephone pairs (G.711 μ-law/A-law,
  AMR-NB, packet loss, RIR, SNR −5..20 dB, 300–3400 Hz band). 3 pairs checked by ear.
- Both are cached on Drive (`raw_subset.tar`, `sim_v1.tar`), so a GPU session restores
  them in minutes. **Not shared or committed:** the CV terms forbid re-sharing the dataset.

**Issues fixed today** (39 tests passing):
- On a GPU machine, `df.enhance` sent features to CUDA while the evaluation model is on CPU
  (4 tests failed on Colab). Fixed by `enhance_device_safe` in `training/finetune/dfwrap.py`.
- Colab's ffmpeg has no AMR-NB. The notebook now installs a static ffmpeg build that has it.
- The Common Voice stream stopped at 13.3 of 21.4 GB: the server closed the connection
  without an error, and the code read that as the end of the file. It now reconnects with an
  HTTP Range request and reuses the same download link, so a reconnect doesn't use one of the
  7 MDC downloads per day. A `.complete` marker stops a half-finished download from being
  treated as done.

**Blocked:** the free Colab GPU quota is used up (it usually comes back within 12–24 h).
Phase 3 baselines (section 4) and the Phase 4 fine-tuning Run A (section 5) are next, as
soon as a GPU is available. Fallbacks: Kaggle (about 30 free GPU h/week) or Colab Pro
(~$10/month; Wilson to decide).

**Still needed from Wilson:** QI local noise recordings, the locked QI test clips with
transcripts, answers to `docs/phase0_messages.md`, and the Colab Pro decision.
**From Gloria:** confirm the interface (8 kHz mono int16 in and out, CPU only).

## Status (updated 30 Nov)

**Phase 0 spike: done and verified on CPU** (`python -m training.finetune.spike_one_step`):
- DeepFilterNet3: 48 kHz, FFT 960, hop 480, lookahead 2, 2.14 M params.
  **Algorithmic latency is 40 ms; the lookahead-0 variant gives 20 ms** and loads the same
  pre-trained weights unchanged (only the padding layers change).
- Forward, loss, backward and optimizer step all work on the 8 kHz → 48 kHz chain, and the
  loss drops on repeated steps (4.22 → 3.04 in 5 steps).
- Loss: DeepFilterNet3's own training loss is MultiResSpecLoss (gamma 0.3, factors
  500/500). It is reused in `training/finetune/dfwrap.py`, computed at 8 kHz (default)
  or at 48 kHz.
- CPU speed: offline enhancement runs at **~25× real time on 1 thread** (target > 5×).
- Compatibility: `deepfilternet` 0.5.6 breaks on current torchaudio (`torchaudio.backend`
  was removed). Fixed by the stub in `training/finetune/df_compat.py`, so no torch
  pinning is needed. Colab hits the same problem, so always import `df_compat` first.

**Phase 1 tooling: done** (built after Phases 2–4; 37 tests passing in total).
`training/data/download.py` streams and selectively extracts every source, so full archives never
touch disk; `training/data/report.py` is the data check gate. Verified live on 30 Nov: all
OpenSLR/DNS URLs resolve (sizes in `training/README.md`), and a real DNS stream extracted files
correctly. That stream exposed a bias: DNS archives are grouped by category, so stopping early
yields mostly one category. Default changed to hash sampling over the whole part.
**Your action:** create the Mozilla Data Collective account, accept the terms on the CV Swahili and
English pages, and create an API key. This can't be automated.
Open business question for Wilson: the paid *Sheng code-switching, mobile money* speech dataset
(4.7 GB) on MDC.

**Phase 2 code: done**, with 9 tests passing (`python -m pytest -q tests`): telephone
simulator, manifest builder, resumable and deterministic pair generator, `sim_v1.yaml`.
Waiting on: dataset downloads (Phase 1) and Wilson's answers (`docs/phase0_messages.md`).

**Phase 3 harness: done**, 24 tests passing in total (`training/eval/`, usage in
`training/README.md`). Smoke-tested end to end with real faster-whisper on Windows TTS clips.
Findings from building it:
- **Lookahead-0 needs fine-tuning, not just a config change.** Without fine-tuning its
  output lags 20 ms: the deep-filter taps were trained centred 2 frames ahead. So effective
  latency stays at 40 ms. The fine-tuning loss on aligned targets must remove this lag, and
  the harness reports it as `output_lag_ms` / `effective_latency_ms`.
- **Whisper hallucination loops break relative WER.** With temperature 0 alone, raw noisy
  WER reached 1116%, which faked an "88% reduction". Fixed by restoring Whisper's
  temperature fallback and making capped WER the Part F metric.
- **Early hint, weak evidence (3 TTS clips, Whisper tiny):** off-the-shelf DF3 damaged
  *clean* 8 kHz speech (WER 29% → 61%, PESQ 4.55 → 3.06); `atten=15` halved the damage.
  If this holds on the real dev data, the safety check is where fine-tuning on
  telephone-band data has the most to gain, and `atten_lim_db` is the fallback.
- RNNoise output delay measured at 20 ms (compensated in `systems.py`).
- QI test-set manifest format for Wilson: `docs/qi_testset_template.csv`.

**Phase 4 loop: done**, 27 tests passing in total (`training/finetune/train.py`, Colab runbook
`training/finetune/colab_finetune.ipynb`). Smoke-tested on CPU with the full pipeline:
40 Windows-TTS sentences → manifests → simulator (96 train / 12 dev pairs) → fine-tune →
resume → evaluation script. **Toy data (2 synthetic voices, synthetic noise): this proves the
code works, not the size of the real gain.**

| model (smoke dev set) | PESQ-NB | SI-SDR dB | output lag | effective latency |
|---|---|---|---|---|
| raw | 1.70 | 7.0 | 0 | 0 ms |
| DF3 off-the-shelf | 2.08 | 3.4 | 0 | 40 ms |
| DF3 fine-tuned (~50 CPU steps) | **2.60** | **7.9** | 0 | 40 ms |
| DF3 lookahead-0, not fine-tuned | 2.08 | −26.1 | 20 ms | 40 ms |
| DF3 lookahead-0, fine-tuned (~100 steps) | 1.68 | 0.5 | **0** | **20 ms** |

Findings:
- Off-the-shelf DF3 *lowered* SI-SDR on telephone-band audio (7.0 → 3.4); fine-tuning fixed
  it (7.9). This is the clearest sign so far that domain fine-tuning is worth it.
- **Fine-tuning removes the lookahead-0 lag** (20 → 0 ms within ~32 steps), so the 20 ms
  model is achievable. It lost quality (PESQ 1.68 vs 2.60) after a short run; whether
  longer GPU training closes the gap is the main open question for Run B.
- Loss alone is not a safe selection rule. It ranked delayed models well, and in one run
  it preferred an epoch with worse clean-speech PESQ. Fixed with hard constraints on lag
  and safety.

## Phase 0 — Setup and agreements (Mon 30 Nov, ~2 h)

**Ask Wilson:**
- [ ] Codec: G.711 A-law / μ-law, or AMR-NB from mobile networks?
- [ ] Do the 50 clips have transcripts? Are key words (names, numbers, places) marked?
- [ ] Which ASR model does Quantum Intelligence use?
- [ ] When will the local noise recordings be available?
- [ ] Agree to the QI split rule above.
- [ ] Is the 30 ms target processing time or end-to-end latency?
- [ ] Free resources only (Colab free tier), or any budget?

**Agree with Gloria (interface contract):**
- [ ] Model operates at 48 kHz inside 8 kHz → 48 kHz → 8 kHz.
- [ ] Deliverable: model directory (`config.ini` + `checkpoints/`) loadable with
      `df.enhance.init_df(model_base_dir=...)`, plus an ONNX export.
- [ ] Swapping models is a config change only; off-the-shelf model stays the baseline.

**Environment:**
- [ ] Windows: `pip install deepfilternet` (inference only).
- [ ] Colab (Linux): load DeepFilterNet3 and run one training step today.
- [ ] Repo layout under `training/` (see README there); audio stays out of git.

## Phase 1 — Data acquisition (30 Nov – 1 Dec)

| Source | What to take | Purpose |
|---|---|---|
| Common Voice Swahili + English (Mozilla Data Collective) | ~3–4k clips each, high upvotes, filtered for cleanliness (SNR / DNSMOS) | Clean target speech |
| MUSAN (OpenSLR 17), noise + music | All | Noise |
| DNS Challenge noise | A few thousand clips: traffic, crowd, wind, music | Noise |
| RIRs (OpenSLR 26/28) | Subset | Room reverb / echo |
| QI local noise recordings | All provided | Tanzanian market / bus-stand noise |
| QI 50 clips (target 200) | **Evaluation only** | Never for training |

- Split train/dev by **speaker** (CV `client_id`); disjoint noise files for train/dev.
- Manifest CSV: path, source, licence, split, duration.
- Download on Colab disk; Google Drive (15 GB free) holds only the generated 8 kHz data.

## Phase 2 — Telephone simulator and dataset v1 (1 Dec)

Noisy chain (`training/simulate/telephony.py`, `mix.py`):
1. Clean speech, optionally convolved with an RIR.
2. Add noise at SNR −5…20 dB, sometimes two noise sources.
3. Random gain (low volume), occasional clipping.
4. Band-pass 300–3400 Hz, resample to 8 kHz.
5. Codec: G.711 μ-law / A-law (numpy), or AMR-NB via ffmpeg when available.
6. Packet loss: Gilbert-Elliott model over 20 ms frames.
7. Save 8 kHz mono 16-bit WAV.

Clean target: the same speech through the same band-limit, codec and **the same dropped
frames**, with no noise. The model learns to remove noise only — it never learns to fill
in or invent speech ("never change the caller's words").

Output: dataset v1 ≈ 10 h of pairs (~1 GB at 8 kHz) + synthetic dev set ≈ 300 pairs.
Listen to 20 samples on headphones before training.

## Phase 3 — Evaluation harness and baselines (1–2 Dec)

`training/eval/evaluate.py` produces every number in Part F of the form:
- PESQ narrow-band (8 kHz), STOI, SI-SDR, DNSMOS (offline)
- WER with faster-whisper (or QI's ASR if shared)
- Key-detail accuracy on words marked by QI
- Safety: WER on clean clips after cleaning (≤ 1 pp worse than unprocessed)

Baselines on synthetic dev + QI dev: raw · RNNoise · DeepFilterNet3 off-the-shelf at
attenuation limits 15 / 20 / 100 dB. Raw-audio WER = the form's "Today (before)" value.
Share numbers with Hassani for the dashboard.

## Phase 4 — Fine-tuning (2–4 Dec)

- **Smoke run by 2 Dec** (mid-point): 1–2 epochs on v1 → first comparison table on dev.
- **Main run:** from DeepFilterNet3 weights, LR ≈ 1e-4 → 1e-5, early stopping on dev;
  checkpoint to Drive every epoch (Colab sessions get cut off).
- **Variant:** lookahead = 0 if the 30 ms limit means end-to-end.
- **If time allows:** dataset v2 with more local noise and AMR samples.
- Checkpoint selection on dev sets only.

## Phase 5 — Final comparison and decision (Fri 4 Dec)

- Run the locked QI test set **once**: off-the-shelf vs fine-tuned (vs lookahead-0).
- Decision rule fixed in advance: switch only if WER improves **and** the clean-clip
  safety check passes.
- One-page results note for Wilson and the team.

## Phase 6 — Export and handover (5–6 Dec)

- **Done 4 Dec: ONNX export of ft_v1_la0** (`training/finetune/export_onnx.py`). One graph for the
  network (8.7 MB, opset 17); STFT, features and inverse STFT stay in libdf. Runtime
  `onnx_enhance.py` needs only numpy, scipy, onnxruntime and deepfilterlib (no torch).
  Parity with PyTorch on the 8 kHz chain (atten 10): max difference 9e-8 (135 dB parity SNR) at
  0.5, 3 and 10 s. RTF 0.020 on 1 CPU thread (PyTorch about 0.03). Tested for both the 20 ms and
  40 ms configs (`tests/test_export_onnx.py`).
- Export the winner to ONNX; check numerical match with PyTorch.
- With Gloria: CPU real-time factor and per-chunk latency.
- Model card: data, settings, metrics, known limits.
- Package `evaluate.py` so Wilson can run it on private recordings on QI servers and
  share only the scores (the adoption measure).

## Phase 7 — Freeze and demo (7–8 Dec)

- Freeze the model version; give Hassani before/after clips and charts.
- 2–3 pitch sentences on the simulated data and the improvement.
- Rehearse.

## Risks and fallbacks

| Risk | Fallback |
|---|---|
| DF training won't run on Colab | Custom training loop; else ship off-the-shelf with tuned attenuation limit |
| Colab time limits | Small dataset, checkpoint every epoch, resume from Drive |
| Fine-tuned model not better by 4 Dec | Keep off-the-shelf; present harness + simulator as the contribution |
| Whisper Swahili WER too noisy | Report relative improvement + PESQ/STOI + key-detail accuracy |

Time budget: 12–15 h/week ≈ 2–3 h/day. If short on time, protect Phase 3 first, then Phase 4.
