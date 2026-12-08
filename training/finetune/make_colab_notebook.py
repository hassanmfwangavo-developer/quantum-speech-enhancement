"""Generates training/finetune/colab_finetune.ipynb (edit here, then re-run:
    python training/finetune/make_colab_notebook.py training/finetune/colab_finetune.ipynb)

Design rule: every project command goes through run(), which executes inside the repo,
streams output and RAISES on failure. Colab's `!cmd` never stops a cell when cmd fails,
which previously let a failed clone silently skip every download and manifest step.
"""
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

* Runtime > Change runtime type > **T4 GPU**.
* Best: open this notebook **from GitHub** (File > Open notebook > GitHub > repo + branch
  `feature/model-training`), so you always get the latest version.
* Everything durable goes to Google Drive (`DRIVE`). After a disconnect, just run all cells again:
  downloads, generated data and training all resume.
* Every command fails **loudly**: if a cell shows a red error, stop and fix it before continuing.

**Never** put Quantum Intelligence test clips into the training data. Checkpoint selection uses the
synthetic dev split only.

---
## How this notebook is organised: the machine-learning pipeline
Every section below starts with a coloured label saying **which stage** it is. Read top to bottom:

```
 SETUP          DATA                                    MODEL                         RESULTS
 ─────          ────                                    ─────                         ───────
 0 Colab/Drive  1 LOAD raw audio ─► 2 CLEAN + SPLIT ─►  5 BASELINE test (before) ─►   7 VALIDATION: pick the model
 1 Code + libs     (download)        (filter, split)    6 TRAINING (+ validation      8 FINAL TEST (QI, once,
                                  3 CHECK the data         every epoch)                  outside this notebook)
                                  4 PREPROCESS: make                                  9 Extra: which ASR for Swahili?
                                    phone-call pairs                                 10 Extra: WER through the live app
```

| Step | Section | Stage | What happens | Input → output |
|---|---|---|---|---|
| – | 0, 1 | Setup | GPU, Google Drive, code, Python libraries | – |
| 1 | 2 | 🟦 **Data loading** | Download clean speech (Common Voice Swahili + English) and noise (MUSAN, DNS, QI office noise) and room echoes (RIRs) | internet → `DATA/raw` |
| 2 | 3a | 🟩 **Data cleaning + splitting** | Keep only good clean speech; decide train vs dev **by speaker** | `raw` → `manifests/*.csv` |
| 3 | 3b | 🟩 **Data check** | Automatic gate: no speaker/file in both splits, no QI test clip leaked, files readable | manifests → `results/data_report.md` |
| 4 | 3c | 🟨 **Preprocessing / augmentation** | Turn clean speech into realistic **phone calls**: noise, echo, 8 kHz phone band, phone codecs, packet loss | manifests → `sim_v1/train` (6,000 pairs), `sim_v1/dev` (300 pairs) |
| 5 | 4 | 🟧 **Baseline testing** | Score the off-the-shelf models on dev: the "before" numbers | `sim_v1/dev` → `results/dev_baselines` |
| 6 | 5 | 🟥 **Training** | Fine-tune DeepFilterNet3; **validation on dev after every epoch** keeps only safe, better checkpoints | `sim_v1/train` + `dev` → `models/ft_v1`, `models/ft_v1_la0` |
| 7 | 6 | 🟪 **Validation / model selection** | Full dev comparison with speech recognition (WER): choose the model to ship | models + dev → `results/dev_ft_v1*` |
| 8 | 7 | ⬛ **Final test** | 5 real QI phone calls, run **once**, locally, never used to choose | see section 7 |
| 9 | 8 | ⬜ Extra | Which speech recogniser (ASR) works best for Swahili? | dev → `results/asr_compare` |
| 10 | 9 | ⬜ Extra | WER through the **live app** (the API the dashboard uses), not offline Python | dev → `results/live_wer_dev` |

### The three data splits (why the model is not cheating)
| Split | What it is | Used for | Never used for |
|---|---|---|---|
| **train** | 6,000 simulated phone calls (~10 h) | learning the weights | measuring results |
| **dev** (validation) | 300 simulated calls, **unseen speakers and unseen noise files** | picking the best epoch, comparing models | training |
| **test** | 5 real QI phone calls (locked) | one final check, after the choice is frozen | training **or** choosing |
""")
md("""
## 0. Setup (run first, every session) · ⚙️ SETUP
Connects Google Drive (where everything durable is saved) and defines the `run()` helper used by every cell.
""")
code("""
import os, subprocess
from google.colab import drive
drive.mount('/content/drive')
DRIVE = '/content/drive/MyDrive/qse'          # shared project folder on Drive
DATA  = '/content/data'                       # fast local disk (lost on disconnect)
QSE   = '/content/qse'                        # the code
REPO_URL = 'https://github.com/hassanmfwangavo-developer/quantum-speech-enhancement.git'
BRANCH = 'feature/model-training'
for d in (DRIVE, DATA):
    os.makedirs(d, exist_ok=True)

SECRETS = []   # strings masked in all printed output (e.g. the GitHub token)

def _mask(s):
    for x in SECRETS:
        s = s.replace(x, '***')
    return s

# deepfilterlib (DeepFilterNet's Rust core) only ships Linux wheels for Python 3.8-3.11, while Colab
# runs a newer Python. All project commands therefore run in a dedicated Python 3.11 venv (created
# in section 1): `python` inside run() resolves to it.
VENV = '/content/venv311'
SITE = f'{VENV}/lib/python3.11/site-packages'

FFBIN = '/content/ffmpeg_static'   # static ffmpeg with AMR-NB, if the system one lacks it (section 1)

def _env():
    env = dict(os.environ, VIRTUAL_ENV=VENV, PATH=f'{FFBIN}:{VENV}/bin:' + os.environ['PATH'])
    # CUDA libs pip-installed with torch (cuDNN/cuBLAS), so faster-whisper (CTranslate2) finds them
    libs = [f'{SITE}/nvidia/{p}/lib' for p in ('cudnn', 'cublas', 'cuda_runtime')]
    env['LD_LIBRARY_PATH'] = ':'.join(libs + [os.environ.get('LD_LIBRARY_PATH', '')])
    return env

def run(cmd, cwd=QSE):
    \"\"\"Run a shell command inside the repo + venv, stream its output, raise if it fails.\"\"\"
    print('$', _mask(cmd), flush=True)
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, env=_env(),
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(_mask(line), end='', flush=True)
    if p.wait() != 0:
        raise RuntimeError(f'FAILED (exit {p.returncode}): {_mask(cmd)}')

!nvidia-smi --query-gpu=name,memory.total --format=csv || echo "WARNING: no GPU (Runtime > Change runtime type > T4 GPU)"
""")
md("""
## 1. Code + dependencies · ⚙️ SETUP
Downloads the project code, installs the libraries (DeepFilterNet, Whisper, codecs) and runs the unit tests.

The repo is **private**, so Colab needs a GitHub token, stored as a Colab secret (never typed into a cell):
1. GitHub > Settings > Developer settings > Personal access tokens > **Tokens (classic)** > Generate new token.
   Scope: **`repo`**. Expiration: **7-30 days** (the token can read all your private repos; keep it short-lived).
   (Fine-grained tokens can't access a repo owned by another personal account, like Hassani's.)
2. Colab **key icon** > Add new secret: name `GITHUB_TOKEN`, paste the token, **Notebook access ON**.
""")
code("""
from google.colab import userdata
try:
    _tok = userdata.get('GITHUB_TOKEN')
    SECRETS.append(_tok)
    AUTH_URL = REPO_URL.replace('https://', f'https://x-access-token:{_tok}@')
except Exception as e:
    raise RuntimeError(f'GITHUB_TOKEN secret not available ({type(e).__name__}). The repo is private: '
                       'add the secret (see the steps above), with Notebook access ON.') from None
if not os.path.exists(f'{QSE}/training'):
    run(f'rm -rf {QSE} && git clone -q -b {BRANCH} {AUTH_URL} {QSE}', cwd='/content')
    run(f'git remote set-url origin {REPO_URL}')      # don't leave the token in .git/config
run(f'git pull -q {AUTH_URL} {BRANCH} && git log --oneline -1')
assert os.path.exists(f'{QSE}/training/data/download.py'), 'clone incomplete: training/ code missing'
os.chdir(QSE)
run('apt-get -qq install -y ffmpeg > /dev/null')
# Python 3.11 venv (see note in section 0). ~3-5 min the first time per session.
if not os.path.exists(f'{VENV}/bin/python'):
    !pip -q install uv
    run(f'uv venv --python 3.11 {VENV}', cwd='/content')
run(f'uv pip install -q --python {VENV}/bin/python torch torchaudio --index-url https://download.pytorch.org/whl/cu124')
run(f'uv pip install -q --python {VENV}/bin/python -r training/requirements-train.txt')
run('python -c "import sys, torch; from training.finetune import df_compat; import df; '
    'print(sys.version.split()[0], \\'| torch\\', torch.__version__, \\'| CUDA available:\\', torch.cuda.is_available())"')
# AMR-NB (mobile-network codec) for the telephone simulation. Colab's ffmpeg lacks it, so fetch a
# static build that includes libopencore_amrnb. Without it, AMR pairs fall back to A-law (still works).
AMR_CHECK = ('python -c "from training.simulate import telephony as T; import numpy as np; '
             'x = (0.1*np.random.default_rng(0).standard_normal(8000)).astype(np.float32); '
             'print(\\'AMR-NB codec:\\', \\'OK\\' if T.amr_available() and len(T.amr_nb_roundtrip(x)) == 8000 else \\'MISSING\\')"')
if not os.path.exists(f'{FFBIN}/ffmpeg'):
    r = subprocess.run('ffmpeg -hide_banner -encoders 2>/dev/null | grep -q libopencore_amrnb', shell=True)
    if r.returncode != 0:
        run(f'mkdir -p {FFBIN} && cd /tmp && '
            'wget -q https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz && '
            f'tar -xJf ffmpeg-release-amd64-static.tar.xz && cp ffmpeg-*-amd64-static/ffmpeg {FFBIN}/', cwd='/tmp')
run(AMR_CHECK)
run('python -m pytest -q tests -p no:warnings')
print('OK: code + dependencies ready')
""")
md("""
## 2. 🟦 STEP 1 · DATA LOADING (Phase 1)
**Where the data comes from.** Nothing is cleaned or changed here; it is only downloaded and extracted.

| Data | Role in training | Source / licence | Cell |
|---|---|---|---|
| Common Voice **Swahili** + **English** | the *clean speech* the model must keep | Mozilla, CC0 | 3rd cell |
| MUSAN, DNS Challenge noise | background *noise* to remove | OpenSLR / Microsoft | 2nd cell |
| OpenSLR RIRs | *room echo* | OpenSLR | 2nd cell |
| QI local noise (Wilson) | real local background noise (noise only, no speech, no test clips) | Quantum Intelligence | 4th cell |

Everything is **streamed and selectively extracted**: full archives never touch disk (CV English is 95 GB).
The extracted subset (~5-8 GB) is tarred to Drive, so later sessions restore it in minutes.
Provenance and licences go to `DATA/sources.csv`.

**Common Voice needs one manual step (Claverfred):**
1. Create an account at https://mozilladatacollective.com and complete your profile.
2. Open each dataset page and **accept its terms** (the API cannot do this):
   * Swahili: https://mozilladatacollective.com/datasets/cmu5sgles002zo1071nphgtby (22.4 GB, CC0)
   * English: https://mozilladatacollective.com/datasets/cmu5jplf300nwmh07iqvk9leo (95 GB, CC0)
3. Create an API key at https://mozilladatacollective.com/profile/credentials. In Colab, click the
   **key icon** > Add new secret: name `MDC_API_KEY`, paste the key, switch **Notebook access ON**.
   Limit: 7 downloads/day.
""")
code("""
# 🟦 DATA LOADING · restore raw data downloaded in an earlier session (saves an hour)
RAW_TAR = f'{DRIVE}/raw_subset.tar'
if os.path.exists(RAW_TAR) and not os.path.exists(f'{DATA}/raw'):
    run(f'tar -xf {RAW_TAR} -C {DATA}')        # restore a previous session's extraction
    print('restored raw data from Drive')
dl = 'python -m training.data.download'
""")
code("""
# 🟦 DATA LOADING · noise + room echoes (no account needed). Approx. stream times on Colab in brackets.
if not os.path.exists(f'{DATA}/raw/musan'):
    run(f'{dl} musan --out {DATA}/raw')                               # 11 GB stream, keeps noise+music (~10 min)
if not os.path.exists(f'{DATA}/raw/RIRS_NOISES'):
    run(f'{dl} rirs --out {DATA}/raw')                                # 1.3 GB (~2 min)
if not os.path.exists(f'{DATA}/raw/dns_noise'):
    run(f'{dl} dns --out {DATA}/raw --parts freesound_000 audioset_000 --keep-frac 0.35')  # 3.5+5.4 GB (~15-30 min)
run(f'du -sh {DATA}/raw/*')
""")
code("""
# 🟦 DATA LOADING · clean speech: Common Voice Swahili + English
# (needs MDC_API_KEY + terms accepted on the website). Skipped cleanly if no key yet.
from google.colab import userdata
try:
    os.environ['MDC_API_KEY'] = userdata.get('MDC_API_KEY')
except Exception as e:   # SecretNotFoundError / NotebookAccessError
    os.environ.pop('MDC_API_KEY', None)
    print(f'MDC_API_KEY not available ({type(e).__name__}): Common Voice skipped for now.\\n'
          'Add it via the key icon (name MDC_API_KEY, Notebook access ON), then re-run this cell.')
if os.environ.get('MDC_API_KEY'):
    if not os.path.exists(f'{DATA}/raw/cv/sw/.complete'):   # a half-finished folder is re-done
        run(f'{dl} mdc --dataset cmu5sgles002zo1071nphgtby --name cv_sw --out {DATA}/raw/cv/sw --target-clips 20000')
    if not os.path.exists(f'{DATA}/raw/cv/en/.complete'):   # a half-finished folder is re-done
        # 95 GB stream (~30-60 min). Smaller alternative: CV 26.0 British English (7.5 GB):
        # --dataset cmrt6zrob000zmm07yqwjlpwi
        run(f'{dl} mdc --dataset cmu5jplf300nwmh07iqvk9leo --name cv_en --out {DATA}/raw/cv/en --target-clips 15000')
""")
code("""
# 🟦 DATA LOADING · Quantum Intelligence local noise (Wilson's Drive folder): 16 kHz mono 10 s segments
QI_NOISE_SRC = f'{DRIVE}/qi_local_noise'          # <- folder Wilson shares
if os.path.exists(QI_NOISE_SRC) and not os.path.exists(f'{DATA}/raw/qi_noise'):
    run(f'{dl} local --src "{QI_NOISE_SRC}" --out {DATA}/raw/qi_noise')
elif not os.path.exists(QI_NOISE_SRC):
    print(f'no QI local noise yet ({QI_NOISE_SRC}); continuing without it')
run(f'du -sh {DATA}/raw/* && cat {DATA}/sources.csv')
run(f'tar -cf {RAW_TAR} -C {DATA} raw sources.csv')    # cache the extracted subset on Drive
""")
md("""
## 3. From raw audio to training pairs (Phase 2)
Three steps, in this order: **3a clean + split → 3b check → 3c preprocess**.
The result (`sim_v1`) is tarred to Drive, so a new session restores it in about 1 minute and skips 3a–3c.
""")
code("""
# Restore the finished training pairs from Drive if they exist; otherwise steps 3a-3c build them.
SIM_TAR = f'{DRIVE}/sim_v1.tar'
R, Mn = f'{DATA}/raw', f'{DATA}/manifests'
bm = 'python -m training.data.build_manifest'
if os.path.exists(SIM_TAR) and not os.path.exists(f'{DATA}/sim_v1'):
    run(f'tar -xf {SIM_TAR} -C {DATA}')
    NEED_BUILD = False
else:
    NEED_BUILD = not os.path.exists(f'{DATA}/sim_v1/train/meta.csv')
print('building sim_v1 in steps 3a-3c' if NEED_BUILD else 'sim_v1 ready: steps 3a-3c will skip')
""")
md("""
### 3a. 🟩 STEP 2 · DATA CLEANING + SPLITTING
Builds **manifests** (CSV lists of usable files). Code: `training/data/build_manifest.py`.

**Cleaning (clean speech, Common Voice):**
* only *validated* clips with **≥ 2 up-votes and 0 down-votes** from other listeners (correct sentence, clear audio);
* **drop clips that are already noisy**: a blind signal-to-noise estimate must be **≥ 20 dB** (`--min-snr 20`),
  because the model learns that its target *is* clean;
* at most **50 clips per speaker**, so a few heavy contributors don't dominate;
* 4,000 Swahili + 3,000 English clips kept.

**Splitting (train vs dev):** decided by a fixed hash of the **speaker** (speech) or **file name** (noise, echoes),
about 5% to dev. So dev voices and dev noises are never heard in training.
QI local noise, if present, is sampled 5× more often because it is scarce but the most realistic.
""")
code("""
# 🟩 DATA CLEANING + SPLITTING → DATA/manifests/{speech,noise,rir}.csv
if NEED_BUILD:
    missing = [n for n, p in [('Common Voice Swahili', f'{R}/cv/sw/.complete'), ('Common Voice English', f'{R}/cv/en/.complete'),
                              ('MUSAN', f'{R}/musan'), ('RIRs', f'{R}/RIRS_NOISES'), ('DNS noise', f'{R}/dns_noise')]
               if not os.path.exists(p)]
    if missing:
        raise RuntimeError('cannot build training pairs yet, missing: ' + ', '.join(missing)
                           + '. Run the section 2 cells first (Common Voice needs MDC_API_KEY).')
    os.makedirs(Mn, exist_ok=True)
    # clean speech: votes filter + drop noisy clips (blind SNR < 20 dB) + per-speaker cap; split by speaker
    run(f'{bm} cv --tsv {R}/cv/sw --lang sw --n 4000 --min-snr 20 --audio-root {R} --out {Mn}/speech_sw.csv')
    run(f'{bm} cv --tsv {R}/cv/en --lang en --n 3000 --min-snr 20 --audio-root {R} --out {Mn}/speech_en.csv')
    run(f'{bm} concat {Mn}/speech_sw.csv {Mn}/speech_en.csv --out {Mn}/speech.csv')
    # noise: split by file name
    run(f'{bm} dir --dir {R}/musan --source musan --audio-root {R} --out {Mn}/n_musan.csv')
    run(f'{bm} dir --dir {R}/dns_noise --source dns --audio-root {R} --out {Mn}/n_dns.csv')
    noise = [f'{Mn}/n_musan.csv', f'{Mn}/n_dns.csv']
    if os.path.exists(f'{R}/qi_noise'):
        # QI local noise is scarce but the most realistic: sample it 5x more often per file
        run(f'{bm} dir --dir {R}/qi_noise --source qi_local --weight 5 --audio-root {R} --out {Mn}/n_qi.csv')
        noise.append(f'{Mn}/n_qi.csv')
    run(f'{bm} concat {" ".join(noise)} --out {Mn}/noise.csv')
    # room echoes
    run(f'{bm} dir --dir {R}/RIRS_NOISES/simulated_rirs --source openslr_rir --audio-root {R} --out {Mn}/rir.csv')
""")
md("""
### 3b. 🟩 STEP 3 · DATA CHECK (automatic gate)
Code: `training/data/report.py`. The cell **stops with an error** if any of these fail:
* a speaker or a file is in **both** train and dev (dev would no longer be "unseen");
* a **QI evaluation clip** is byte-identical to a training file (test leakage);
* more than 1% of listed files are missing.

It also warns about clipped, silent or unreadable audio and writes hours per split/language to
`results/data_report.md` on Drive.
""")
code("""
# 🟩 DATA CHECK: speaker overlap, missing/bad audio, leakage of QI eval clips. Raises on FAIL.
if NEED_BUILD:
    os.makedirs(f'{DRIVE}/results', exist_ok=True)
    run(f'python -m training.data.report --manifests {Mn} --audio-root {R} '
        f'--eval {DRIVE}/qi_eval --out {DRIVE}/results/data_report.md')
""")
md("""
### 3c. 🟨 STEP 4 · PREPROCESSING / AUGMENTATION: make realistic phone calls
Code: `training/simulate/mix.py`, settings: `training/simulate/configs/sim_v1.yaml`.
Each training example is a **pair**: the same sentence as a *noisy phone call* (model input) and *clean* (target).
For every pair, randomly:

| Effect | Setting | Why |
|---|---|---|
| speech loudness | −38 to −16 dBFS | quiet and loud callers |
| background noise | SNR −5 to +20 dB; 30% get a second noise | very noisy to fairly clean calls |
| room echo | 30% of clips | callers in rooms/halls |
| clipping | 10% of clips | overloaded cheap microphones |
| phone band | 300–3,400 Hz, **8 kHz** | what a phone line carries |
| phone codec | μ-law 35%, A-law 35%, AMR-NB 30% | what the network does to the voice |
| packet loss | 50% of clips, up to 8% of 20 ms frames | dropped audio on mobile networks |

Train clips are cut to 3–10 s; dev clips keep the **whole sentence** so word error rate can be measured.
Output: `sim_v1/train` (6,000 pairs, ~10 h) and `sim_v1/dev` (300 pairs).
During training (step 6) each clip is also randomly cropped to 3 s and its level shifted ±6 dB.
""")
code("""
# 🟨 PREPROCESSING: clean speech → simulated 8 kHz phone-call pairs (noisy/ + clean/ + meta.csv)
if NEED_BUILD:
    import yaml
    cfg = yaml.safe_load(open(f'{QSE}/training/simulate/configs/sim_v1.yaml'))
    cfg.update(out_root=f'{DATA}/sim_v1', audio_root=R,
               manifests={k: f'{Mn}/{k}.csv' for k in ('speech', 'noise', 'rir')})
    yaml.safe_dump(cfg, open(f'{DATA}/sim_v1.yaml', 'w'))
    run(f'python -m training.simulate.mix --config {DATA}/sim_v1.yaml --split dev')
    run(f'python -m training.simulate.mix --config {DATA}/sim_v1.yaml --split train')
    run(f'tar -cf {SIM_TAR} -C {DATA} sim_v1')     # save to Drive for later sessions
run(f'ls {DATA}/sim_v1/train/noisy | wc -l && ls {DATA}/sim_v1/dev/noisy | wc -l')
""")
md("Listen before training (headphones): each example plays the **noisy phone call**, then the **clean target**.")
code("""
# 🟨 PREPROCESSING check: listen to 3 dev pairs
import IPython.display as ipd, glob
for f in sorted(glob.glob(f'{DATA}/sim_v1/dev/noisy/*.wav'))[:3]:
    print(f); ipd.display(ipd.Audio(f)); ipd.display(ipd.Audio(f.replace('/noisy/', '/clean/')))
""")
md("""
## 4. 🟧 STEP 5 · BASELINE TESTING: the "before" numbers (Phase 3)
Before training anything, measure what we must beat, on the **dev** split.
* **Cell 1 (spike):** a GPU sanity check: the model loads, one training step runs, the loss goes down.
  It works even without downloaded data.
* **Cell 2 (baselines):** scores *no cleaning* (`raw`), RNNoise and off-the-shelf DeepFilterNet3 with
  speech recognition (Whisper small): word error rate (WER), PESQ/STOI quality, delay, and a
  **safety** check (does cleaning *clean* speech change the words?). Code: `training/eval/evaluate.py`.
""")
code("""
# 🟧 BASELINE TESTING · GPU sanity check (load, one training step, loss decreases)
run('python -m training.finetune.spike_one_step --device cuda'
    + (f' --pairs {DATA}/sim_v1/dev' if os.path.exists(f'{DATA}/sim_v1/dev') else ''))
""")
code("""
# 🟧 BASELINE TESTING · off-the-shelf systems on dev → results/dev_baselines
run(f'python -m training.eval.evaluate --data {DATA}/sim_v1/dev --asr small --asr-device cuda '
    f'--asr-compute-type float16 --safety --systems raw rnnoise df3 df3:atten=15 df3:la0=1 '
    f'--out {DRIVE}/results/dev_baselines')
""")
md("""
## 5. 🟥 STEP 6 · TRAINING (with validation after every epoch) (Phase 4)
**Training** = supervised transfer learning: start from pre-trained DeepFilterNet3 and keep training it on
our `sim_v1/train` pairs (noisy phone call in, clean speech as the target). Code: `training/finetune/train.py`.
* Each step: random 3 s crops, batch 16, loss = multi-resolution spectral loss on 8 kHz audio,
  optimiser AdamW with warm-up then decay, gradient clipping.
* **Run A** (`ft_v1`): DeepFilterNet3 as-is, 40 ms delay, 10 epochs, lr 1e-4.
* **Run B** (`ft_v1_la0`): look-ahead removed (20 ms delay, meets the 30 ms target), 15 epochs, lr 3e-4.
  **This is the shipped model.**

**Validation (built into training)**: after every epoch the model is scored on the **dev** split
(dev loss, PESQ, SI-SDR, delay, and PESQ when cleaning *clean* speech).
An epoch is saved as `best` **only if** it beats the best so far (starting from the pre-trained model)
**and** adds no delay (`--max-lag-ms`) **and** doesn't damage clean speech (`--safety-tol`).
Training never sees dev audio; dev only decides which checkpoint to keep.
Checkpoints and resume state are on Drive: re-run the same cell after a disconnect and it continues.
""")
code("""
# 🟥 TRAINING · Run A (40 ms) → DRIVE/models/ft_v1
run(f'python -m training.finetune.train --train {DATA}/sim_v1/train --dev {DATA}/sim_v1/dev '
    f'--out {DRIVE}/models/ft_v1 --epochs 10 --batch 16 --seg-sec 3 --lr 1e-4 --workers 2')
""")
code("""
# 🟥 TRAINING · Run B (20 ms, shipped) → DRIVE/models/ft_v1_la0
# lookahead-0 needs more steps and a higher LR to re-align its filter taps.
# --patience 15: early epochs may still lag (not eligible as best); don't let that stop training.
run(f'python -m training.finetune.train --train {DATA}/sim_v1/train --dev {DATA}/sim_v1/dev '
    f'--out {DRIVE}/models/ft_v1_la0 --lookahead0 --epochs 15 --batch 16 --seg-sec 3 --lr 3e-4 '
    f'--patience 15 --workers 2')
""")
md("**Validation curves:** one row per epoch (epoch 120 = the pre-trained model). `best` marks the kept checkpoints.")
code("""
# 🟥 TRAINING → validation log per epoch
import pandas as pd
for m in ('ft_v1', 'ft_v1_la0'):
    p = f'{DRIVE}/models/{m}/train_log.csv'
    if os.path.exists(p): print(m); display(pd.read_csv(p))
""")
md("""
## 6. 🟪 STEP 7 · VALIDATION / MODEL SELECTION on the dev set
The full comparison that **chooses the model to ship**, on the same 300 dev calls as the baselines:
raw vs off-the-shelf vs our fine-tuned models, with speech recognition (WER), quality, delay and safety.
Still **dev data only**: the QI test clips are not used here.
""")
code("""
# 🟪 VALIDATION · Run A vs baselines on dev → results/dev_ft_v1
systems = ['raw', 'df3', 'df3:atten=15'] + [f'"df:dir={DRIVE}/models/{m},name={m}"' for m in ('ft_v1', 'ft_v1_la0')
                                            if os.path.exists(f'{DRIVE}/models/{m}/config.ini')]
# GPU: all 300 dev clips (~20-30 min). CPU only: 100 clips (Whisper on 2 CPU cores is slow).
# Progress is saved to Drive every 10 clips: after a disconnect, just re-run this cell.
import torch
GPU = torch.cuda.is_available()
asr_flags = '--asr-device cuda --asr-compute-type float16' if GPU else '--asr-device cpu --asr-compute-type int8 --limit 100'
print('GPU' if GPU else 'CPU only: evaluating 100 clips')
run(f'python -m training.eval.evaluate --data {DATA}/sim_v1/dev --asr small {asr_flags} '
    f'--safety --threads 1 --systems {" ".join(systems)} '
    f'--out {DRIVE}/results/dev_ft_v1')
print(open(f'{DRIVE}/results/dev_ft_v1/summary.md').read())
""")
md("""
### Run B vs Run A (20 ms vs 40 ms), same dev set, same attenuation settings
raw and ft_v1+atten10 come from the ASR cache, so only the la0 systems are new work.
""")
code("""
# 🟪 VALIDATION · Run B vs Run A on dev → results/dev_ft_v1_la0
import torch
GPU = torch.cuda.is_available()
asr_flags = '--asr-device cuda --asr-compute-type float16' if GPU else '--asr-device cpu --asr-compute-type int8 --limit 100'
M = f'{DRIVE}/models'
systems = ['raw', f'"df:dir={M}/ft_v1,atten=10,name=ft_v1_atten10"',
          f'"df:dir={M}/ft_v1_la0,name=ft_v1_la0"', f'"df:dir={M}/ft_v1_la0,atten=10,name=ft_v1_la0_atten10"']
run(f'python -m training.eval.evaluate --data {DATA}/sim_v1/dev --asr small {asr_flags} '
    f'--safety --threads 1 --systems {" ".join(systems)} --out {DRIVE}/results/dev_ft_v1_la0')
print(open(f'{DRIVE}/results/dev_ft_v1_la0/summary.md').read())
""")

md("""
## 7. ⬛ STEP 8 · FINAL TEST on real QI phone calls (not run in this notebook)
The **test** split: 5 real Quantum Intelligence phone calls (8 kHz, 4.8 min, Swahili–English mixed),
with reference transcripts corrected by hand. It is **locked**:
* run **once**, only after the model choice was frozen on dev (step 7);
* run **locally on a laptop CPU** with `--private` (only totals are saved: no clip names, transcripts or audio),
  so customer recordings never go to Colab, Drive or GitHub;
* **never** used for training or for choosing a model.

Recogniser: Whisper large-v3, language forced to Swahili. Results (`docs/PLAN_Claverfred_Model_Training.md`):

| System | WER % | CER % | Delay |
|---|---|---|---|
| raw (no cleaning) | 74.6 | 47.7 | 0 ms |
| off-the-shelf DeepFilterNet3 | 88.0 | 61.4 | 40 ms |
| Run A + 10 dB limit | 79.1 | 48.0 | 40 ms |
| **Run B + 10 dB limit (shipped)** | **75.1** | **42.0** | **20 ms** |

**After the test: packaging.** The shipped model is exported to ONNX for a torch-free runtime
(`python -m training.finetune.export_onnx`), with a parity check against PyTorch.
""")
md("""
## 8. ⬜ EXTRA · Which speech recogniser (ASR) works best for Swahili? (dev set only)
Scores Whisper (small, large-v3) against African-language and Swahili fine-tunes (Sunbird 51-language,
Microsoft Paza, and four Swahili Whisper-small models) on the **same** `sim_v1/dev` phone audio, same decoding,
same text normalisation. Code: `training/eval/compare_asr.py`.
Read the **noisy:sw** table: **✓ better** means a model beat large-v3 by more than chance.
* Development data only: the script refuses any `qi/`, `qi_test/` or `official_evaluation/` path.
* First run downloads about 10 GB of models. Results and a resume cache go to Drive, so re-run after a disconnect.
* Needs sections 0, 1 and 3 (setup, code, `sim_v1`). Optional Colab secret `HF_TOKEN` only lifts download rate limits.
* A model that fails to download or load is listed under *Not run*; the others still run.
""")
code("""
# ⬜ EXTRA · Swahili ASR comparison on dev → DRIVE/results/asr_compare. Edit MODELS/AUDIO as needed.
from google.colab import userdata
from IPython.display import Markdown, display
ASR_OUT = f'{DRIVE}/results/asr_compare'
AUDIO = 'noisy'                       # 'noisy' (phone calls), 'clean', or 'both' (twice the time)
MODELS = ['whisper-large-v3',         # baseline (listed first) = our QI-test ASR
          'whisper-small', 'sunbird-51', 'paza-turbo',
          'mollel-small', 'cdli-small', 'mwangi-small', 'adoamesh-small']

run(f'uv pip install -q --python {VENV}/bin/python transformers')   # hf: models; faster-whisper is already in
try:
    os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN'); SECRETS.append(os.environ['HF_TOKEN'])
except Exception:
    pass                              # all candidates are public

dev = f'{DATA}/sim_v1/dev'
if not os.path.exists(f'{dev}/meta.csv'):    # section 3 not run this session: restore just the dev split
    run(f"tar -xf {DRIVE}/sim_v1.tar -C {DATA} --wildcards 'sim_v1/dev/*'")

args = f'--data {dev} --language sw --audio {AUDIO} --device auto --models {" ".join(MODELS)}'
run(f'python -m training.eval.compare_asr {args} --allow-download --limit 2 --no-cache --out /content/asr_probe')
run(f'python -m training.eval.compare_asr {args} --out {ASR_OUT}')
display(Markdown(open(f'{ASR_OUT}/summary.md', encoding='utf-8').read()))
""")

md("""
## 9. ⬜ EXTRA · WER through the live app (integrated pipeline) on the dev set
Section 6 scores the model **offline**: Python calls the model directly. This section measures what the
**dashboard actually does**: it starts the real FastAPI service (`api/main.py`) and sends every dev call through
it over HTTP: upload → clean with **Run B** (`deepfilter_runb`, 20 ms, 10 dB limit) → download → transcribe
before & after with the service's own Whisper. Code: `scripts/measure_live_wer.py`.
* Compare with section 6's **ft_v1_la0_atten10** row (same model, same ASR size, same clips). A big gap means
  the app path (streaming runtime, 16-bit audio, fallback) changes the result.
* Every clip is checked for **fallback**: if the service quietly returned unprocessed audio, the run is marked
  invalid instead of looking like "no change".
* Dev data only: the script refuses `qi/`, `qi_test/` and `official_evaluation/` paths. Only totals are saved.
* The app code is on the **integration branch** (`APP_BRANCH`), cloned next to the training code.
  The Run B loader **refuses GPU PyTorch**, so the service gets its own CPU venv, and Whisper also runs on the
  CPU, as on the demo laptop. That is slow on Colab's 2 cores: `LIMIT = 100` clips takes about 30-60 min.
* Needs sections 0, 1, 3 (`sim_v1`) and the trained models on Drive (`models/ft_v1`, `models/ft_v1_la0`).
""")
code("""
# ⬜ EXTRA · live-app WER on dev → DRIVE/results/live_wer_dev
import glob, json, shutil, hashlib, time, urllib.request
from IPython.display import Markdown, display
APP_BRANCH = 'integration/full-pipeline'   # branch with api/, Run B runtime and scripts/measure_live_wer.py
APP = '/content/qse_app'                   # separate clone: the training code in QSE is not touched
APP_VENV = '/content/venv_app'             # CPU-only PyTorch (the Run B loader refuses GPU builds)
ASR = 'small'                              # same Whisper size as the offline dev evaluation (section 6)
LIMIT = 100                                # dev clips; None = all 300 (2-3 h on CPU)
LIVE_OUT = f'{DRIVE}/results/live_wer_dev'
# Run B identity, as declared in models/experiments/ft_v1_runb_e131/streaming-model.json
RUNB = {'version': 'ft_v1_la0-run-b-epoch131', 'checkpoint': 'checkpoints/model_131.ckpt.best',
        'checkpoint_sha256': 'e73b4e80b21cc58d4520400505bb273b4489e03ab0c228f827fd16cb3fdbb9b9',
        'config_sha256': '6fd82652cef2b90375512df15cf028040ac09f9ce353792a4b8ff24e43222b9b'}
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()

# 1. App code: full clone (the supplier source is extracted from git history)
if not os.path.exists(f'{APP}/api'):
    run(f'git clone -q -b {APP_BRANCH} {AUTH_URL} {APP}', cwd='/content')
    run(f'git remote set-url origin {REPO_URL}', cwd=APP)
run(f'git pull -q {AUTH_URL} {APP_BRANCH} && git log --oneline -1', cwd=APP)
assert os.path.exists(f'{APP}/scripts/measure_live_wer.py'), \\
    f'{APP_BRANCH} has no scripts/measure_live_wer.py yet: push it (with evaluation/live_client.py and api/asr.py) first'

# 2. CPU venv for the service (Python 3.11: the API needs audioop)
if not os.path.exists(f'{APP_VENV}/bin/python'):
    run(f'uv venv --python 3.11 {APP_VENV}', cwd='/content')
pip = f'uv pip install -q --python {APP_VENV}/bin/python'
run(f'{pip} torch torchaudio --index-url https://download.pytorch.org/whl/cpu', cwd=APP)
run(f'{pip} -r requirements.txt deepfilternet==0.5.6 deepfilterlib==0.5.6 faster-whisper==1.2.1 '
    'soundfile psutil httpx', cwd=APP)
APP_ENV = dict(os.environ, VIRTUAL_ENV=APP_VENV, PATH=f'{APP_VENV}/bin:' + os.environ['PATH'],
               CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               RAYON_NUM_THREADS='1', QUANTUM_ASR_MODEL=ASR, QUANTUM_ASR_THREADS='2', QUANTUM_ASR_TIMEOUT='600')
def app_run(cmd):
    print('$', _mask(cmd), flush=True)
    subprocess.run(cmd, shell=True, cwd=APP, env=APP_ENV, check=True)

# 3. Models from Drive: Run A (identity check for the supplier source) and the Run B bundle (hash-checked)
if not os.path.exists(f'{APP}/models/ft_v1/config.ini'):
    shutil.copytree(f'{DRIVE}/models/ft_v1', f'{APP}/models/ft_v1')
bundle = f'{APP}/models/experiments/ft_v1_runb_e131'
os.makedirs(f'{bundle}/checkpoints', exist_ok=True)
shutil.copy(f'{DRIVE}/models/ft_v1_la0/config.ini', f'{bundle}/config.ini')
ckpt = next((c for c in sorted(glob.glob(f'{DRIVE}/models/ft_v1_la0/checkpoints/*.best'))
             if sha(c) == RUNB['checkpoint_sha256']), None)
assert ckpt, 'Run B checkpoint (epoch 131) not found on Drive: models/ft_v1_la0/checkpoints/*.best'
shutil.copy(ckpt, f'{bundle}/{RUNB["checkpoint"]}')
assert sha(f'{bundle}/config.ini') == RUNB['config_sha256'], 'models/ft_v1_la0/config.ini differs from shipped Run B'
json.dump(RUNB, open(f'{bundle}/streaming-model.json', 'w'), indent=2)
if not os.path.exists(f'{APP}/work/model-optimization/supplier/SOURCE_MANIFEST.json'):
    app_run('python scripts/prepare_supplier_experiment.py')
app_run(f'python -c "from faster_whisper.utils import download_model as d; print(d(\\'{ASR}\\'))"')  # service never downloads

# 4. Dev data (restore just the dev split if section 3 wasn't run this session)
dev = f'{DATA}/sim_v1/dev'
if not os.path.exists(f'{dev}/meta.csv'):
    run(f"tar -xf {DRIVE}/sim_v1.tar -C {DATA} --wildcards 'sim_v1/dev/*'")

# 5. Start the service, wait until Run B and Whisper are ready, measure, stop
log = open('/content/live_api.log', 'w')
server = subprocess.Popen(f'{APP_VENV}/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1',
                          shell=True, cwd=APP, env=APP_ENV, stdout=log, stderr=subprocess.STDOUT)
try:
    for _ in range(120):
        try:
            h = json.load(urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=5)); break
        except Exception:
            assert server.poll() is None, open('/content/live_api.log').read()[-3000:]
            time.sleep(5)
    else:
        raise RuntimeError('service did not start: see /content/live_api.log')
    models = json.load(urllib.request.urlopen('http://127.0.0.1:8000/api/models'))['models']
    print('ASR:', h['asr'], '| Run B ready:', any(m['name'] == 'deepfilter_runb' and m['ready'] for m in models))
    limit = f'--limit {LIMIT}' if LIMIT else ''
    app_run(f'python scripts/measure_live_wer.py --data {dev} --safety {limit} --out {LIVE_OUT}')
finally:
    server.terminate(); server.wait(30); log.close()

display(Markdown(open(f'{LIVE_OUT}/summary.md', encoding='utf-8').read()))
# Live vs offline (section 6), same model and ASR size
offline = f'{DRIVE}/results/dev_ft_v1_la0/summary.json'
if os.path.exists(offline):
    off = json.load(open(offline))
    live = json.load(open(f'{LIVE_OUT}/summary.json'))['groups']
    pct = lambda v: '–' if v is None else f'{100 * v:.1f}'
    o = lambda name, inp: off['summary'].get(name, {}).get(inp, {}).get('wer_pct')
    of = lambda v: '–' if v is None else f'{v:.1f}'
    display(Markdown(
        f"**Live app vs offline evaluation (WER %).** Offline: {off['meta'].get('n_items')} dev clips; live: "
        f"{live['noisy:all']['n_clips']} (first {LIMIT or 'all'}). Similar numbers = the app path doesn't change the result.\\n\\n"
        '| | Offline (section 6) | Live app |\\n|---|---|---|\\n'
        f"| Noisy, raw | {of(o('raw', 'noisy'))} | {pct(live['noisy:all']['raw']['wer'])} |\\n"
        f"| Noisy, Run B + 10 dB | {of(o('ft_v1_la0_atten10', 'noisy'))} | {pct(live['noisy:all']['enhanced']['wer'])} |\\n"
        + (f"| Clean, Run B + 10 dB (safety) | {of(o('ft_v1_la0_atten10', 'clean'))} | "
           f"{pct(live['clean:all']['enhanced']['wer'])} |\\n" if 'clean:all' in live else '')))
""")

nb ={"cells": cells,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
for c in nb["cells"]:
    lines = c["source"].split("\n")
    c["source"] = [l + "\n" for l in lines[:-1]] + [lines[-1]]
json.dump(nb, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("cells:", len(cells))
