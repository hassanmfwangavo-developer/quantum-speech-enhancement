"""Fine-tune DeepFilterNet3 on simulated 8 kHz telephone pairs (Phase 4).

    python -m training.finetune.train --train data/sim_v1/train --dev data/sim_v1/dev \
        --out /content/drive/MyDrive/qse/models/ft_v1                       # Colab GPU
    python -m training.finetune.train ... --lookahead0 --out .../ft_v1_la0   # 20 ms variant

Output dir = a DeepFilterNet model dir that `init_df(model_base_dir=out)` and
`training.eval.evaluate --systems df:dir=<out>` load directly:
    out/config.ini
    out/checkpoints/model_120.ckpt.best     pre-trained weights (the baseline / fallback)
    out/checkpoints/model_<e>.ckpt          last N fine-tuned epochs (e = 121, 122, ...)
    out/checkpoints/model_<e>.ckpt.best     ONLY written when epoch e beats the best so far
                                            on the dev set, starting from the pre-trained score
    out/train_state.pt                      optimizer/scheduler/epoch -> resume after Colab cut-off
    out/train_log.csv                       one row per epoch (also epoch 120 = pre-trained)

Model selection uses the synthetic dev split only (never Quantum Intelligence test clips).
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import random
import re
import shutil
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from . import dfwrap as W
from training.eval import metrics as M

SR = W.TEL_SR


# --------------------------------------------------------------------------- data
def list_pairs(d: str) -> list[tuple[str, str]]:
    noisy = sorted(glob.glob(os.path.join(d, "noisy", "*.wav")))
    pairs = [(n, os.path.join(d, "clean", os.path.basename(n))) for n in noisy]
    pairs = [p for p in pairs if os.path.exists(p[1])]
    if not pairs:
        raise SystemExit(f"no noisy/clean pairs in {d}")
    return pairs


class PairDataset(Dataset):
    """Random (train) or centred (dev) fixed-length crops of 8 kHz pairs."""

    def __init__(self, pairs, seg_sec: float, train: bool):
        self.pairs, self.L, self.train = pairs, int(seg_sec * SR), train

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        n, _ = sf.read(self.pairs[i][0], dtype="float32")
        c, _ = sf.read(self.pairs[i][1], dtype="float32")
        m = min(len(n), len(c))
        n, c = n[:m], c[:m]
        if m >= self.L:
            s = random.randint(0, m - self.L) if self.train else (m - self.L) // 2
            n, c = n[s:s + self.L], c[s:s + self.L]
        else:
            n, c = np.pad(n, (0, self.L - m)), np.pad(c, (0, self.L - m))
        if self.train and random.random() < 0.5:   # level augmentation, same gain on both
            g = 10 ** (random.uniform(-6, 6) / 20)
            peak = max(np.abs(n).max(), np.abs(c).max(), 1e-6)
            g = min(g, 0.99 / peak)
            n, c = n * g, c * g
        return n.astype(np.float32), c.astype(np.float32)


def collate(b):
    return np.stack([x[0] for x in b]), np.stack([x[1] for x in b])


# --------------------------------------------------------------------------- model dir
def ckpt_epoch(p: str) -> int:
    return int(re.search(r"_(\d+)\.ckpt", os.path.basename(p)).group(1))


def prepare_out_dir(base: str, out: Path, lookahead0: bool) -> int:
    """Create out/ from the base model dir (once). Returns the base checkpoint epoch."""
    if not (out / "config.ini").exists():
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(Path(base) / "config.ini", out / "config.ini")
        (out / "checkpoints").mkdir(exist_ok=True)
        best = sorted(glob.glob(str(Path(base) / "checkpoints" / "*.ckpt.best")), key=ckpt_epoch)[-1]
        shutil.copy(best, out / "checkpoints" / os.path.basename(best))
        if lookahead0:
            import configparser
            cp = configparser.ConfigParser()
            cp.read(out / "config.ini")
            cp["df"]["df_lookahead"], cp["deepfilternet"]["conv_lookahead"] = "0", "0"
            with open(out / "config.ini", "w") as f:
                cp.write(f)
    cps = glob.glob(str(out / "checkpoints" / "*.ckpt.best"))
    return min(ckpt_epoch(p) for p in cps)


def save_ckpt(model, out: Path, epoch: int, best: bool, keep: int = 3):
    d = out / "checkpoints"
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(sd, d / f"model_{epoch}.ckpt")
    if best:
        torch.save(sd, d / f"model_{epoch}.ckpt.best")
    for p in sorted(glob.glob(str(d / "model_*.ckpt")), key=ckpt_epoch)[:-keep]:
        os.remove(p)


# --------------------------------------------------------------------------- validation
@torch.no_grad()
def validate(model, st, loss_fn, dev_loader, dev_pairs, n_metric: int, device) -> dict:
    model.eval()
    tot, n = 0.0, 0
    for noisy, clean in dev_loader:
        spec, erb, sfeat, cspec = W.batch_features(st, model, noisy, clean, device)
        enh = model(spec.clone(), erb, sfeat)[0]
        tot += loss_fn(enh, cspec).item() * len(noisy)
        n += len(noisy)
    res = {"val_loss": tot / n}
    # whole-clip metrics on the deployment chain (noisy input, and clean input = safety)
    pesq, sdr, lag, pesq_clean = [], [], [], []
    for npath, cpath in dev_pairs[:n_metric]:
        x, _ = sf.read(npath, dtype="float32")
        c, _ = sf.read(cpath, dtype="float32")
        m = min(len(x), len(c))
        x, c = x[:m], c[:m]
        y = W.enhance_8k(model, st, x)
        pesq.append(M.pesq_nb(c, y))
        sdr.append(M.si_sdr(c, y))
        lag.append(1000 * M.output_lag(x, y) / SR)
        pesq_clean.append(M.pesq_nb(c, W.enhance_8k(model, st, c)))
    nm = lambda v: float(np.nanmean(v)) if len(v) and not np.all(np.isnan(v)) else float("nan")
    res.update(val_pesq=nm(pesq), val_sisdr=nm(sdr), val_lag_ms=float(np.median(lag)) if lag else 0.0,
               val_clean_pesq=nm(pesq_clean))
    return res


SELECT = {"loss": ("val_loss", "min"), "pesq": ("val_pesq", "max"), "sisdr": ("val_sisdr", "max")}


def better(a: float, b: float, mode: str, min_delta: float) -> bool:
    if math.isnan(a):
        return False
    return a < b - min_delta if mode == "min" else a > b + min_delta


def eligible(v: dict, ref_clean_pesq: float, max_lag_ms: float, safety_tol: float) -> tuple[bool, str]:
    """Hard constraints for 'best', independent of the selection metric:
    - no added delay: PESQ aligns signals itself, so a delayed model can score well
      while breaking the latency budget (seen with lookahead-0 before fine-tuning);
    - word safety: enhancing *clean* speech must not get worse than the pre-trained model
      by more than `safety_tol` PESQ (the 'never change the caller's words' rule)."""
    if abs(v["val_lag_ms"]) > max_lag_ms:
        return False, f"lag {v['val_lag_ms']:.0f}ms"
    if not math.isnan(ref_clean_pesq) and v["val_clean_pesq"] < ref_clean_pesq - safety_tol:
        return False, f"safety {v['val_clean_pesq']:.2f}<{ref_clean_pesq - safety_tol:.2f}"
    return True, ""


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, help="dir with noisy/ clean/ (simulator output)")
    ap.add_argument("--dev", required=True, help="synthetic dev dir (checkpoint selection)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=None, help="base model dir (default: DeepFilterNet3)")
    ap.add_argument("--lookahead0", action="store_true", help="fine-tune the 20 ms lookahead-0 variant")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps-per-epoch", type=int, default=0, help="0 = one pass over train set")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seg-sec", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-min", type=float, default=1e-6)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--clip-grad", type=float, default=1.0)
    ap.add_argument("--loss-domain", default="8k", choices=["8k", "48k"])
    ap.add_argument("--freeze", nargs="*", default=[], help="param-name prefixes to freeze, e.g. enc")
    ap.add_argument("--select", default="loss", choices=list(SELECT))
    ap.add_argument("--min-delta", type=float, default=0.0, help="required improvement over best")
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--max-lag-ms", type=float, default=2.0, help="best must not delay the speech")
    ap.add_argument("--safety-tol", type=float, default=0.1,
                    help="best may lose at most this much clean-input PESQ vs pre-trained")
    ap.add_argument("--val-metric-clips", type=int, default=100)
    ap.add_argument("--max-dev", type=int, default=0, help="cap dev clips (0 = all)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    base_epoch = prepare_out_dir(a.base or W.base_model_dir(), out, a.lookahead0)
    state_path = out / "train_state.pt"
    resume = torch.load(state_path, map_location="cpu", weights_only=False) if state_path.exists() else None

    # model: always load the pre-trained checkpoint from out/ (resume overrides weights below)
    model, st, info = W.load(str(out), epoch=base_epoch)
    model = model.to(a.device)
    if resume:
        model.load_state_dict(resume["model"])
    for name, p in model.named_parameters():
        p.requires_grad = not any(name.startswith(f) for f in a.freeze)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"model: {info['params'] / 1e6:.2f} M params ({sum(p.numel() for p in params) / 1e6:.2f} M trainable), "
          f"lookahead {info['lookahead_frames']} -> {info['algorithmic_latency_ms']:.0f} ms, device {a.device}")

    train_pairs, dev_pairs = list_pairs(a.train), list_pairs(a.dev)
    if a.max_dev:
        dev_pairs = dev_pairs[: a.max_dev]
    tl = DataLoader(PairDataset(train_pairs, a.seg_sec, True), batch_size=a.batch, shuffle=True,
                    num_workers=a.workers, collate_fn=collate, drop_last=True,
                    persistent_workers=a.workers > 0)
    dl = DataLoader(PairDataset(dev_pairs, max(a.seg_sec, 4.0), False), batch_size=a.batch,
                    num_workers=0, collate_fn=collate)
    steps = a.steps_per_epoch or len(tl)
    total = steps * a.epochs
    print(f"data: {len(train_pairs)} train / {len(dev_pairs)} dev pairs, {steps} steps/epoch, {total} total")

    loss_fn = W.TimeDomainLoss(st, a.loss_domain).to(a.device)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)

    def lr_at(step):
        if step < a.warmup_steps:
            return a.lr * (step + 1) / a.warmup_steps
        t = min(1.0, (step - a.warmup_steps) / max(1, total - a.warmup_steps))
        return a.lr_min + 0.5 * (a.lr - a.lr_min) * (1 + math.cos(math.pi * t))

    key, mode = SELECT[a.select]
    log_path = out / "train_log.csv"
    fields = ["epoch", "step", "lr", "train_loss", "val_loss", "val_pesq", "val_sisdr", "val_lag_ms",
              "val_clean_pesq", "best", "minutes"]

    def log_row(row):
        new = not log_path.exists()
        with open(log_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
        print("  " + "  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))

    if resume:
        opt.load_state_dict(resume["opt"])
        epoch, step, best, bad = resume["epoch"], resume["step"], resume["best"], resume["bad"]
        ref_clean = resume["ref_clean_pesq"]
        print(f"resumed after epoch {epoch} (best {key}={best:.4f})")
    else:
        # epoch `base_epoch` = the pre-trained model: the score fine-tuning has to beat
        t0 = time.time()
        v = validate(model, st, loss_fn, dl, dev_pairs, a.val_metric_clips, a.device)
        epoch, step, bad = base_epoch, 0, 0
        ref_clean = v["val_clean_pesq"]
        ok, why = eligible(v, ref_clean, a.max_lag_ms, a.safety_tol)
        # if the pre-trained model itself violates a constraint (lookahead-0 lag), any
        # eligible fine-tuned epoch beats it
        best = v[key] if ok else (math.inf if mode == "min" else -math.inf)
        log_row({"epoch": epoch, "step": 0, "lr": 0.0, "train_loss": float("nan"), **v,
                 "best": "pretrained" if ok else f"pretrained (ineligible: {why})",
                 "minutes": (time.time() - t0) / 60})

    t_start = time.time()
    it = iter(tl)
    while epoch < base_epoch + a.epochs and bad < a.patience:
        epoch += 1
        model.train()
        run, t0 = 0.0, time.time()
        for _ in range(steps):
            try:
                noisy, clean = next(it)
            except StopIteration:
                it = iter(tl)
                noisy, clean = next(it)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            spec, erb, sfeat, cspec = W.batch_features(st, model, noisy, clean, a.device)
            enh = model(spec.clone(), erb, sfeat)[0]
            loss = loss_fn(enh, cspec)
            if not torch.isfinite(loss):
                print("  non-finite loss, skipping batch")
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, a.clip_grad)
            opt.step()
            run += loss.item()
            step += 1
        v = validate(model, st, loss_fn, dl, dev_pairs, a.val_metric_clips, a.device)
        ok, why = eligible(v, ref_clean, a.max_lag_ms, a.safety_tol)
        is_best = ok and better(v[key], best, mode, a.min_delta)
        if is_best:
            best, bad = v[key], 0
        else:
            bad += 1
        save_ckpt(model, out, epoch, is_best)
        log_row({"epoch": epoch, "step": step, "lr": lr_at(step), "train_loss": run / steps, **v,
                 "best": "yes" if is_best else (f"no ({why})" if why else ""),
                 "minutes": (time.time() - t0) / 60})
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "step": step,
                    "best": best, "bad": bad, "ref_clean_pesq": ref_clean, "args": vars(a)}, state_path)

    reason = "patience" if bad >= a.patience else "max epochs"
    bests = sorted(glob.glob(str(out / "checkpoints" / "*.ckpt.best")), key=ckpt_epoch)
    print(f"done ({reason}, {(time.time() - t_start) / 60:.1f} min). best {key}={best:.4f}; "
          f"`best` checkpoint = {os.path.basename(bests[-1])}"
          + ("  (pre-trained model was never beaten)" if ckpt_epoch(bests[-1]) == base_epoch else ""))
    if math.isinf(best):
        print("WARNING: no checkpoint met the constraints (lag / safety). This model dir falls back to "
              "the pre-trained weights, which are themselves ineligible: do NOT deploy it. Train longer.")


if __name__ == "__main__":
    main()
