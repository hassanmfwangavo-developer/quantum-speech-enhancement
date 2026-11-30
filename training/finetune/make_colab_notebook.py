import json
import sys

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n")})


md("""
# Quantum Speech Enhancement: DeepFilterNet3 fine-tuning (Colab GPU)
Owner: Claverfred (Model Training & Fine-Tuning Lead). Plan: `docs/PLAN_Claverfred_Model_Training.md`.

Runtime > Change runtime type > **T4 GPU**. Everything durable goes to Google Drive (`DRIVE`). The
training loop resumes automatically from `train_state.pt` after a Colab disconnect, so just re-run
the cells top to bottom.

**Never** put Quantum Intelligence test clips into the training data. Checkpoint selection uses the
synthetic dev split only.
""")
code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
from google.colab import drive
drive.mount('/content/drive')
DRIVE = '/content/drive/MyDrive/qse'          # shared project folder on Drive
DATA  = '/content/data'                       # fast local disk (lost on disconnect)
import os; os.makedirs(DRIVE, exist_ok=True); os.makedirs(DATA, exist_ok=True)
""")
md("## 1. Code + dependencies\nPrivate GitHub repo: use a fine-grained read-only token, or keep a zip of the repo on Drive.")
code("""
REPO_URL = 'https://github.com/hassanmfwangavo-developer/quantum-speech-enhancement.git'
BRANCH = 'feature/model-training'
import os
if not os.path.exists('/content/qse'):
    !git clone -b {BRANCH} {REPO_URL} /content/qse
%cd /content/qse
!git pull -q
!apt-get -qq install -y ffmpeg > /dev/null
!pip -q install deepfilternet pesq pystoi pyrnnoise faster-whisper soundfile pyyaml
!ffmpeg -hide_banner -encoders 2>/dev/null | grep -c amrnb   # 1 = AMR-NB codec simulation available
!python -m pytest -q tests -p no:warnings
""")
md("""
## 2. Datasets (Phase 1)
Everything is **streamed and selectively extracted**: full archives never touch disk (CV English is 95 GB).
The extracted subset (~5-8 GB) is tarred to Drive once, so later sessions restore it in minutes.
Provenance and licences go to `DATA/sources.csv`.

**Before running, Common Voice needs one manual step (Claverfred):**
1. Create an account at https://mozilladatacollective.com and complete your profile.
2. Open each dataset page and **accept its terms** (the API cannot do this):
   * Swahili: https://mozilladatacollective.com/datasets/cmu5sgles002zo1071nphgtby (22.4 GB, CC0)
   * English: https://mozilladatacollective.com/datasets/cmu5jplf300nwmh07iqvk9leo (95 GB, CC0)
3. Create an API key at https://mozilladatacollective.com/profile/credentials and store it as the Colab
   secret `MDC_API_KEY` (key icon in the left bar). Limit: 7 downloads/day.
""")
code("""
RAW_TAR = f'{DRIVE}/raw_subset.tar'
%cd /content/qse
if os.path.exists(RAW_TAR) and not os.path.exists(f'{DATA}/raw'):
    !tar -xf {RAW_TAR} -C {DATA}          # restore a previous session's extraction
""")
code("""
# Noise + RIRs (no account needed). Approx. stream times on Colab in brackets.
dl = 'python -m training.data.download'
if not os.path.exists(f'{DATA}/raw/musan'):
    !{dl} musan --out {DATA}/raw                                   # 11 GB stream, keeps noise+music (~10 min)
if not os.path.exists(f'{DATA}/raw/RIRS_NOISES'):
    !{dl} rirs --out {DATA}/raw                                    # 1.3 GB (~2 min)
if not os.path.exists(f'{DATA}/raw/dns_noise'):
    !{dl} dns --out {DATA}/raw --parts freesound_000 audioset_000 --keep-frac 0.35   # 3.5 + 5.4 GB (~15-30 min)
""")
code("""
# Common Voice (needs MDC_API_KEY + terms accepted on the website)
from google.colab import userdata
os.environ['MDC_API_KEY'] = userdata.get('MDC_API_KEY')
if not os.path.exists(f'{DATA}/raw/cv/sw'):
    !{dl} mdc --dataset cmu5sgles002zo1071nphgtby --name cv_sw --out {DATA}/raw/cv/sw --target-clips 20000
if not os.path.exists(f'{DATA}/raw/cv/en'):
    # 95 GB stream (~30-60 min). Smaller alternative: CV 26.0 British English (7.5 GB),
    # --dataset cmrt6zrob000zmm07yqwjlpwi
    !{dl} mdc --dataset cmu5jplf300nwmh07iqvk9leo --name cv_en --out {DATA}/raw/cv/en --target-clips 15000
""")
code("""
# Quantum Intelligence local noise (Wilson's Drive folder): 16 kHz mono 10 s segments
QI_NOISE_SRC = f'{DRIVE}/qi_local_noise'          # <- folder Wilson shares
if os.path.exists(QI_NOISE_SRC) and not os.path.exists(f'{DATA}/raw/qi_noise'):
    !{dl} local --src "{QI_NOISE_SRC}" --out {DATA}/raw/qi_noise
!du -sh {DATA}/raw/* ; cat {DATA}/sources.csv
!tar -cf {RAW_TAR} -C {DATA} raw sources.csv       # cache the extracted subset on Drive
""")
md("## 3. Manifests + simulated telephone pairs (Phase 2)\nGenerated pairs are tarred to Drive, so a new session restores them in about 1 minute instead of regenerating.")
code("""
%cd /content/qse
SIM_TAR = f'{DRIVE}/sim_v1.tar'
R, Mn = f'{DATA}/raw', f'{DATA}/manifests'
bm = 'python -m training.data.build_manifest'
if os.path.exists(SIM_TAR) and not os.path.exists(f'{DATA}/sim_v1'):
    !tar -xf {SIM_TAR} -C {DATA}
elif not os.path.exists(f'{DATA}/sim_v1/train/meta.csv'):
    !{bm} cv --tsv {R}/cv/sw --lang sw --n 4000 --min-snr 20 --audio-root {R} --out {Mn}/speech_sw.csv
    !{bm} cv --tsv {R}/cv/en --lang en --n 3000 --min-snr 20 --audio-root {R} --out {Mn}/speech_en.csv
    !{bm} concat {Mn}/speech_sw.csv {Mn}/speech_en.csv --out {Mn}/speech.csv
    !{bm} dir --dir {R}/musan --source musan --audio-root {R} --out {Mn}/n_musan.csv
    !{bm} dir --dir {R}/dns_noise --source dns --audio-root {R} --out {Mn}/n_dns.csv
    # QI local noise is scarce but the most realistic: sample it 5x more often per file
    !{bm} dir --dir {R}/qi_noise --source qi_local --weight 5 --audio-root {R} --out {Mn}/n_qi.csv
    !{bm} concat {Mn}/n_musan.csv {Mn}/n_dns.csv {Mn}/n_qi.csv --out {Mn}/noise.csv
    !{bm} dir --dir {R}/RIRS_NOISES/simulated_rirs --source openslr_rir --audio-root {R} --out {Mn}/rir.csv
    # Data check gate: speaker overlap, missing/bad audio, leakage of QI eval clips. Stops on FAIL.
    rc = os.system(f'python -m training.data.report --manifests {Mn} --audio-root {R} '
                   f'--eval {DRIVE}/qi_eval --out {DRIVE}/results/data_report.md')
    assert rc == 0, 'data report FAILED: read results/data_report.md before generating pairs'
    import yaml
    cfg = yaml.safe_load(open('training/simulate/configs/sim_v1.yaml'))
    cfg.update(out_root=f'{DATA}/sim_v1', audio_root=R,
               manifests={k: f'{Mn}/{k}.csv' for k in ('speech', 'noise', 'rir')})
    yaml.safe_dump(cfg, open(f'{DATA}/sim_v1.yaml', 'w'))
    !python -m training.simulate.mix --config {DATA}/sim_v1.yaml --split dev
    !python -m training.simulate.mix --config {DATA}/sim_v1.yaml --split train
    !tar -cf {SIM_TAR} -C {DATA} sim_v1
!ls {DATA}/sim_v1/train/noisy | wc -l; ls {DATA}/sim_v1/dev/noisy | wc -l
""")
md("Listen before training (headphones):")
code("""
import IPython.display as ipd, glob
for f in sorted(glob.glob(f'{DATA}/sim_v1/dev/noisy/*.wav'))[:3]:
    print(f); ipd.display(ipd.Audio(f)); ipd.display(ipd.Audio(f.replace('/noisy/', '/clean/')))
""")
md("## 4. Spike on GPU + baselines (Phase 3): the 'Today (before)' numbers")
code("""
!python -m training.finetune.spike_one_step --pairs {DATA}/sim_v1/dev --device cuda
!python -m training.eval.evaluate --data {DATA}/sim_v1/dev --asr small --asr-device cuda --asr-compute-type float16 --safety --systems raw rnnoise df3 df3:atten=15 df3:la0=1 --out {DRIVE}/results/dev_baselines
""")
md("""
## 5. Fine-tuning (Phase 4): checkpoints + resume state on Drive
* Run A: DeepFilterNet3 as-is (40 ms). Run B, only if the 30 ms target is end-to-end: lookahead-0 (20 ms).
* `best` is only written when an epoch beats the **pre-trained** model on dev, **and** adds no delay,
  **and** doesn't damage clean speech (`--max-lag-ms`, `--safety-tol`).
* Re-run the same cell after a disconnect: it resumes.
""")
code("""
!python -m training.finetune.train --train {DATA}/sim_v1/train --dev {DATA}/sim_v1/dev --out {DRIVE}/models/ft_v1 --epochs 10 --batch 16 --seg-sec 3 --lr 1e-4 --workers 2
""")
code("""
# Run B (optional): lookahead-0 needs more steps and a higher LR to re-align its filter taps
!python -m training.finetune.train --train {DATA}/sim_v1/train --dev {DATA}/sim_v1/dev --out {DRIVE}/models/ft_v1_la0 --lookahead0 --epochs 15 --batch 16 --seg-sec 3 --lr 3e-4 --workers 2
""")
code("""
import pandas as pd
for m in ('ft_v1', 'ft_v1_la0'):
    p = f'{DRIVE}/models/{m}/train_log.csv'
    if os.path.exists(p): print(m); display(pd.read_csv(p))
""")
md("## 6. Compare on the dev set (synthetic; QI test clips only on 4 Dec, once)")
code("""
!python -m training.eval.evaluate --data {DATA}/sim_v1/dev --asr small --asr-device cuda --asr-compute-type float16 --safety --threads 1 --systems raw df3 df3:atten=15 "df:dir={DRIVE}/models/ft_v1,name=ft_v1" "df:dir={DRIVE}/models/ft_v1_la0,name=ft_v1_la0" --out {DRIVE}/results/dev_ft_v1
print(open(f'{DRIVE}/results/dev_ft_v1/summary.md').read())
""")

nb = {"cells": cells,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
for c in nb["cells"]:
    lines = c["source"].split("\n")
    c["source"] = [l + "\n" for l in lines[:-1]] + [lines[-1]]
json.dump(nb, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("cells:", len(cells))
