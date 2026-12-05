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
""")
md("## 0. Setup (run first, every session)")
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
## 1. Code + dependencies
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
## 2. Datasets (Phase 1)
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
RAW_TAR = f'{DRIVE}/raw_subset.tar'
if os.path.exists(RAW_TAR) and not os.path.exists(f'{DATA}/raw'):
    run(f'tar -xf {RAW_TAR} -C {DATA}')        # restore a previous session's extraction
    print('restored raw data from Drive')
dl = 'python -m training.data.download'
""")
code("""
# Noise + RIRs (no account needed). Approx. stream times on Colab in brackets.
if not os.path.exists(f'{DATA}/raw/musan'):
    run(f'{dl} musan --out {DATA}/raw')                               # 11 GB stream, keeps noise+music (~10 min)
if not os.path.exists(f'{DATA}/raw/RIRS_NOISES'):
    run(f'{dl} rirs --out {DATA}/raw')                                # 1.3 GB (~2 min)
if not os.path.exists(f'{DATA}/raw/dns_noise'):
    run(f'{dl} dns --out {DATA}/raw --parts freesound_000 audioset_000 --keep-frac 0.35')  # 3.5+5.4 GB (~15-30 min)
run(f'du -sh {DATA}/raw/*')
""")
code("""
# Common Voice (needs MDC_API_KEY + terms accepted on the website). Skipped cleanly if no key yet.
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
# Quantum Intelligence local noise (Wilson's Drive folder): 16 kHz mono 10 s segments
QI_NOISE_SRC = f'{DRIVE}/qi_local_noise'          # <- folder Wilson shares
if os.path.exists(QI_NOISE_SRC) and not os.path.exists(f'{DATA}/raw/qi_noise'):
    run(f'{dl} local --src "{QI_NOISE_SRC}" --out {DATA}/raw/qi_noise')
elif not os.path.exists(QI_NOISE_SRC):
    print(f'no QI local noise yet ({QI_NOISE_SRC}); continuing without it')
run(f'du -sh {DATA}/raw/* && cat {DATA}/sources.csv')
run(f'tar -cf {RAW_TAR} -C {DATA} raw sources.csv')    # cache the extracted subset on Drive
""")
md("## 3. Manifests + simulated telephone pairs (Phase 2)\nGenerated pairs are tarred to Drive, so a new session restores them in about 1 minute instead of regenerating.")
code("""
SIM_TAR = f'{DRIVE}/sim_v1.tar'
R, Mn = f'{DATA}/raw', f'{DATA}/manifests'
bm = 'python -m training.data.build_manifest'
if os.path.exists(SIM_TAR) and not os.path.exists(f'{DATA}/sim_v1'):
    run(f'tar -xf {SIM_TAR} -C {DATA}')
elif not os.path.exists(f'{DATA}/sim_v1/train/meta.csv'):
    missing = [n for n, p in [('Common Voice Swahili', f'{R}/cv/sw/.complete'), ('Common Voice English', f'{R}/cv/en/.complete'),
                              ('MUSAN', f'{R}/musan'), ('RIRs', f'{R}/RIRS_NOISES'), ('DNS noise', f'{R}/dns_noise')]
               if not os.path.exists(p)]
    if missing:
        raise RuntimeError('cannot build training pairs yet, missing: ' + ', '.join(missing)
                           + '. Run the section 2 cells first (Common Voice needs MDC_API_KEY).')
    os.makedirs(Mn, exist_ok=True)
    run(f'{bm} cv --tsv {R}/cv/sw --lang sw --n 4000 --min-snr 20 --audio-root {R} --out {Mn}/speech_sw.csv')
    run(f'{bm} cv --tsv {R}/cv/en --lang en --n 3000 --min-snr 20 --audio-root {R} --out {Mn}/speech_en.csv')
    run(f'{bm} concat {Mn}/speech_sw.csv {Mn}/speech_en.csv --out {Mn}/speech.csv')
    run(f'{bm} dir --dir {R}/musan --source musan --audio-root {R} --out {Mn}/n_musan.csv')
    run(f'{bm} dir --dir {R}/dns_noise --source dns --audio-root {R} --out {Mn}/n_dns.csv')
    noise = [f'{Mn}/n_musan.csv', f'{Mn}/n_dns.csv']
    if os.path.exists(f'{R}/qi_noise'):
        # QI local noise is scarce but the most realistic: sample it 5x more often per file
        run(f'{bm} dir --dir {R}/qi_noise --source qi_local --weight 5 --audio-root {R} --out {Mn}/n_qi.csv')
        noise.append(f'{Mn}/n_qi.csv')
    run(f'{bm} concat {" ".join(noise)} --out {Mn}/noise.csv')
    run(f'{bm} dir --dir {R}/RIRS_NOISES/simulated_rirs --source openslr_rir --audio-root {R} --out {Mn}/rir.csv')
    # Data check gate: speaker overlap, missing/bad audio, leakage of QI eval clips. Raises on FAIL.
    os.makedirs(f'{DRIVE}/results', exist_ok=True)
    run(f'python -m training.data.report --manifests {Mn} --audio-root {R} '
        f'--eval {DRIVE}/qi_eval --out {DRIVE}/results/data_report.md')
    import yaml
    cfg = yaml.safe_load(open(f'{QSE}/training/simulate/configs/sim_v1.yaml'))
    cfg.update(out_root=f'{DATA}/sim_v1', audio_root=R,
               manifests={k: f'{Mn}/{k}.csv' for k in ('speech', 'noise', 'rir')})
    yaml.safe_dump(cfg, open(f'{DATA}/sim_v1.yaml', 'w'))
    run(f'python -m training.simulate.mix --config {DATA}/sim_v1.yaml --split dev')
    run(f'python -m training.simulate.mix --config {DATA}/sim_v1.yaml --split train')
    run(f'tar -cf {SIM_TAR} -C {DATA} sim_v1')
run(f'ls {DATA}/sim_v1/train/noisy | wc -l && ls {DATA}/sim_v1/dev/noisy | wc -l')
""")
md("Listen before training (headphones):")
code("""
import IPython.display as ipd, glob
for f in sorted(glob.glob(f'{DATA}/sim_v1/dev/noisy/*.wav'))[:3]:
    print(f); ipd.display(ipd.Audio(f)); ipd.display(ipd.Audio(f.replace('/noisy/', '/clean/')))
""")
md("""
## 4. Spike on GPU + baselines (Phase 3): the 'Today (before)' numbers
The spike works without any downloaded data (synthetic pairs); the baselines need section 3.
""")
code("""
run('python -m training.finetune.spike_one_step --device cuda'
    + (f' --pairs {DATA}/sim_v1/dev' if os.path.exists(f'{DATA}/sim_v1/dev') else ''))
""")
code("""
run(f'python -m training.eval.evaluate --data {DATA}/sim_v1/dev --asr small --asr-device cuda '
    f'--asr-compute-type float16 --safety --systems raw rnnoise df3 df3:atten=15 df3:la0=1 '
    f'--out {DRIVE}/results/dev_baselines')
""")
md("""
## 5. Fine-tuning (Phase 4): checkpoints + resume state on Drive
* Run A: DeepFilterNet3 as-is (40 ms). Run B, only if the 30 ms target is end-to-end: lookahead-0 (20 ms).
* `best` is only written when an epoch beats the **pre-trained** model on dev, **and** adds no delay,
  **and** doesn't damage clean speech (`--max-lag-ms`, `--safety-tol`).
* Re-run the same cell after a disconnect: it resumes.
""")
code("""
run(f'python -m training.finetune.train --train {DATA}/sim_v1/train --dev {DATA}/sim_v1/dev '
    f'--out {DRIVE}/models/ft_v1 --epochs 10 --batch 16 --seg-sec 3 --lr 1e-4 --workers 2')
""")
code("""
# Run B (optional): lookahead-0 needs more steps and a higher LR to re-align its filter taps.
# --patience 15: early epochs may still lag (not eligible as best); don't let that stop training.
run(f'python -m training.finetune.train --train {DATA}/sim_v1/train --dev {DATA}/sim_v1/dev '
    f'--out {DRIVE}/models/ft_v1_la0 --lookahead0 --epochs 15 --batch 16 --seg-sec 3 --lr 3e-4 '
    f'--patience 15 --workers 2')
""")
code("""
import pandas as pd
for m in ('ft_v1', 'ft_v1_la0'):
    p = f'{DRIVE}/models/{m}/train_log.csv'
    if os.path.exists(p): print(m); display(pd.read_csv(p))
""")
md("## 6. Compare on the dev set (synthetic; QI test clips only on 4 Dec, once)")
code("""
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
