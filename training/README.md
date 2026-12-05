# training/ — data simulation, fine-tuning, evaluation (Claverfred)

Plan: [../docs/PLAN_Claverfred_Model_Training.md](../docs/PLAN_Claverfred_Model_Training.md)

```
training/
  data/download.py             Phase 1: stream + selectively extract MUSAN, RIRs, DNS noise, Common Voice
                               (Mozilla Data Collective API), QI local noise; logs data/sources.csv
  data/build_manifest.py       manifests: CV (speaker-split, SNR filter), noise/RIR folders (+ weights)
  data/report.py               data check gate: speaker overlap, bad audio, QI-clip leakage, hours, disk
  simulate/telephony.py        band-pass, G.711 μ/A-law, AMR-NB (ffmpeg), packet loss, RIR, SNR mix
  simulate/mix.py              generates (noisy, clean) 8 kHz pairs + meta.csv
  simulate/configs/sim_v1.yaml dataset v1 parameters
  finetune/df_compat.py        makes deepfilternet 0.5.6 import on modern torchaudio (import first!)
  finetune/dfwrap.py           load DF3 / lookahead-0 variant, 8k<->48k chain, loss, RTF
  finetune/spike_one_step.py   Phase 0 spike: load, train step, overfit check, CPU RTF
  finetune/train.py            fine-tuning loop: resumable, selection with lag + safety guards
  finetune/colab_finetune.ipynb  Colab GPU runbook: deps, data, baselines, training, comparison
  eval/metrics.py              PESQ-NB, STOI, SI-SDR, output lag, WER/CER, key-detail hits
  eval/systems.py              raw | rnnoise | df3[:atten=,la0=] | df:dir=<fine-tuned model>
  eval/asr.py                  faster-whisper (offline, CPU int8), disk-cached transcripts
  eval/evaluate.py             runs systems x clips -> summary.md / summary.json / per_clip.csv
  export/                      Phase 6 ONNX export (to do)
```

## Data rules
- Audio never goes into git (`.gitignore` blocks `data/`, `*.wav`, …).
- Quantum Intelligence clips are **evaluation only**: never in a training manifest.
- Model/checkpoint selection uses the synthetic **dev** split only.

## Phase 1: datasets (verified 30 Nov 2026)
| source | command | size streamed | kept | licence |
|---|---|---|---|---|
| MUSAN (OpenSLR 17) | `download musan` | 11.1 GB | noise + music | CC BY 4.0 |
| RIRs (OpenSLR 28) | `download rirs` | 1.3 GB | all except pointsource (MUSAN duplicates) | Apache 2.0 |
| DNS5 noise | `download dns --parts freesound_000 audioset_000` | 3.5 + 5.4 GB | ~35% by hash | CC0 / CC BY 4.0 |
| CV 27.0 Swahili | `download mdc --dataset cmu5sgles002zo1071nphgtby` | 22.4 GB | ~20k clips + TSVs | CC0 |
| CV 27.0 English | `download mdc --dataset cmu5jplf300nwmh07iqvk9leo` | 95 GB | ~15k clips + TSVs | CC0 |
| QI local noise | `download local --src <folder>` | n/a | 10 s 16 kHz segments | QI internal |

- **Common Voice needs a manual step:** you need an MDC account, the terms accepted on each dataset page (the
  API cannot do it), and an API key in `MDC_API_KEY`. Limit: 7 downloads/day.
- Streams resume after a dropped connection (HTTP Range), and samples are chosen by filename hash
  (deterministic). Don't use `--max-files` on DNS: its archives are grouped by category, so
  stopping early gives a biased sample (seen live: 10 of 15 files were "door").
- Not used: *Read Speech in Kenyan Swahili* (CC BY-NC, non-commercial). *Sheng code-switching,
  mobile money* (paid, custom licence) is very relevant to the problem, but buying it is Wilson's decision.
- After building manifests, run the gate (it exits non-zero on FAIL):
  `python -m training.data.report --manifests data/manifests --audio-root data/raw --eval data/qi --out data/report.md`

## Quick start
```bash
python -m venv .venv && .venv/Scripts/activate        # Linux/Colab: source .venv/bin/activate
pip install -r training/requirements-train.txt
python -m pytest -q tests                              # simulator tests, no datasets needed

# 1. manifests (after downloading into data/raw/)
python -m training.data.build_manifest cv --tsv data/raw/cv/sw/validated.tsv \
    --clips-dir data/raw/cv/sw/clips --lang sw --n 4000 --min-snr 20 --out data/manifests/speech_sw.csv
python -m training.data.build_manifest cv --tsv data/raw/cv/en/validated.tsv \
    --clips-dir data/raw/cv/en/clips --lang en --n 3000 --min-snr 20 --out data/manifests/speech_en.csv
python -m training.data.build_manifest concat data/manifests/speech_sw.csv data/manifests/speech_en.csv \
    --out data/manifests/speech.csv
python -m training.data.build_manifest dir --dir data/raw/musan/noise --source musan --out data/manifests/n_musan.csv
python -m training.data.build_manifest dir --dir data/raw/dns_noise   --source dns   --out data/manifests/n_dns.csv
python -m training.data.build_manifest dir --dir data/raw/qi_noise    --source qi_local --out data/manifests/n_qi.csv
python -m training.data.build_manifest concat data/manifests/n_*.csv --out data/manifests/noise.csv
python -m training.data.build_manifest dir --dir data/raw/rirs --source openslr_rir --out data/manifests/rir.csv

# 2. listen test first, then the full set
python -m training.simulate.mix --config training/simulate/configs/sim_v1.yaml --split dev --limit 20
python -m training.simulate.mix --config training/simulate/configs/sim_v1.yaml --split dev
python -m training.simulate.mix --config training/simulate/configs/sim_v1.yaml --split train
```
Generation is deterministic per pair and resumable (existing pairs are skipped).
AMR-NB needs `ffmpeg` with `libopencore_amrnb` (Colab: `apt install ffmpeg`); without it
those pairs fall back to A-law (`codec.amr_fallback`).

## Evaluation (Phase 3)
```bash
# synthetic dev set: baselines (dev clips carry their Common Voice sentence -> WER works)
python -m training.eval.evaluate --data data/sim_v1/dev --asr small --safety \
    --systems raw rnnoise df3 df3:atten=15 df3:la0=1 --out results/dev_baselines

# Quantum Intelligence clips (manifest format: docs/qi_testset_template.csv)
python -m training.eval.evaluate --manifest data/qi/dev.csv --asr small --safety --save-audio \
    --systems raw df3 df3:atten=15 --out results/qi_dev_baselines

# Wilson, on private recordings: only aggregate scores leave the server
python -m training.eval.evaluate --manifest private.csv --asr small --safety --private --out scores
```
Outputs: `summary.md` (tables + Part F PASS/FAIL vs raw), `summary.json` (for Hassani's
dashboard), `per_clip.csv` (with ASR hypotheses), `audio/<system>/` with `--save-audio`.
Every run is appended to `results/run_log.csv`, so runs on the locked test set are visible.

How to read it:
- **WER (capped)** is the headline. Per-clip errors are capped at the reference length,
  because Whisper's hallucination loops on noise can push raw WER past 1000% and fake a
  "big reduction". Uncapped WER and a hallucination count are also shown.
- **Safety** rows: each system run on the *clean* clips. Part F requires ≤ 1 pp worse WER.
- **Effective latency** = algorithmic latency + measured output lag (cross-correlation).
  It catches models that add delay to the speech itself: the lookahead-0 variant
  *without fine-tuning* lags 20 ms, so it is still 40 ms effective.
- RTF is measured with 1 torch thread (`--threads`); < 0.2 means faster than 5× real time.

## Fine-tuning (Phase 4)
Run on Colab with `training/finetune/colab_finetune.ipynb`. Core command:
```bash
python -m training.finetune.train --train data/sim_v1/train --dev data/sim_v1/dev \
    --out models/ft_v1 --epochs 10 --batch 16 --seg-sec 3 --lr 1e-4
# 20 ms variant (only if the 30 ms target means end-to-end delay):
python -m training.finetune.train ... --out models/ft_v1_la0 --lookahead0 --epochs 15 --lr 3e-4
```
- The output dir **is** a DeepFilterNet model dir. It loads with
  `init_df(model_base_dir=...)` and with `--systems df:dir=models/ft_v1` in the evaluation script.
- It starts with the pre-trained checkpoint (`model_120.ckpt.best`) and logs the pre-trained
  dev score as epoch 120. A fine-tuned `.best` is written **only** if an epoch beats it, so
  if fine-tuning never helps, the dir still loads the pre-trained model.
- Constraints on "best", on top of `--select loss|pesq|sisdr`:
  `--max-lag-ms 2` (must not delay the speech) and `--safety-tol 0.1` (clean-input PESQ may
  drop at most 0.1 vs pre-trained).
- Resumes automatically from `train_state.pt`; the per-epoch log is in `train_log.csv`.
- Loss: DeepFilterNet3's own multi-resolution loss, computed on the 8 kHz output (`--loss-domain 8k`).

## Interface contract with the pipeline (Gloria)
- Chain: 8 kHz → upsample 48 kHz → DeepFilterNet → downsample 8 kHz (same resampler both sides).
- Delivery: model dir loadable by `df.enhance.init_df(model_base_dir=...)` + ONNX export.
- Default model stays off-the-shelf DeepFilterNet3; switching is config-only.
