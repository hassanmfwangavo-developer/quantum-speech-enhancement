"""Phase 0 spike: prove we can fine-tune DeepFilterNet3 on 8 kHz telephone pairs.

Checks, in order (each prints PASS/FAIL):
  1. load off-the-shelf DeepFilterNet3 (+ latency/params report)
  2. load the lookahead-0 variant from the same weights (~20 ms latency)
  3. build a batch through the 8k -> 48k chain and run forward + loss + backward + step
  4. loss decreases when repeatedly stepping on the same batch (overfit sanity check)
  5. CPU real-time factor of offline enhancement on the 8 kHz chain

Usage:
  python -m training.finetune.spike_one_step                       # synthetic pairs
  python -m training.finetune.spike_one_step --pairs data/sim_v1/dev  # real simulated pairs
  python -m training.finetune.spike_one_step --device cuda           # on Colab
"""
from __future__ import annotations

import argparse
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from . import dfwrap as W


def synthetic_pairs(n: int, sec: float, seed: int = 0):
    """Harmonic 'speech' + noise passed through the real telephone simulator."""
    import yaml
    from training.simulate import mix

    cfg = yaml.safe_load(Path("training/simulate/configs/sim_v1.yaml").read_text())
    rng = np.random.default_rng(seed)
    sr = cfg["work_sr"]
    noisy, clean = [], []
    for i in range(n):
        t = np.arange(int((sec + 1) * sr)) / sr
        f0 = 120 + 40 * rng.random() + 20 * np.sin(2 * np.pi * 0.5 * t)
        ph = 2 * np.pi * np.cumsum(f0) / sr
        s = sum(np.sin(k * ph) / k for k in range(1, 20)) * np.clip(np.sin(2 * np.pi * 4 * t), 0, None)
        noise = [rng.standard_normal(len(t)).astype(np.float32) for _ in range(2)]
        p = mix.sample_params(cfg, rng)
        p.update(segment_sec=sec, use_rir=False, codec="alaw")
        a, b = mix.simulate_pair(s.astype(np.float32), noise, None, p, cfg, rng)
        noisy.append(a)
        clean.append(b)
    return np.stack(noisy), np.stack(clean)


def file_pairs(d: str, n: int, sec: float):
    files = sorted((Path(d) / "noisy").glob("*.wav"))[:n]
    L = int(sec * W.TEL_SR)
    fix = lambda x: np.pad(x, (0, max(0, L - len(x))))[:L]
    noisy = [fix(sf.read(f, dtype="float32")[0]) for f in files]
    clean = [fix(sf.read(Path(d) / "clean" / f.name, dtype="float32")[0]) for f in files]
    return np.stack(noisy), np.stack(clean)


def check(name, fn):
    t = time.perf_counter()
    try:
        out = fn()
        print(f"[PASS] {name}  ({time.perf_counter() - t:.1f}s)")
        return out
    except Exception:
        print(f"[FAIL] {name}")
        traceback.print_exc()
        return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", help="dir with noisy/ and clean/ 8 kHz wavs (default: synthetic)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--sec", type=float, default=3.0)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--loss-domain", default="8k", choices=["8k", "48k"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)

    res = check("1. load DeepFilterNet3", lambda: W.load())
    if res is None:
        return 1
    model, st, info = res
    print("     ", info)

    tmp = tempfile.mkdtemp(prefix="dfla0_")
    res0 = check("2. load lookahead-0 variant (same weights)", lambda: W.load(
        W.make_variant_dir(info["model_dir"], f"{tmp}/DeepFilterNet3_la0", 0, 0)))
    if res0:
        print("      algorithmic latency:", f"{info['algorithmic_latency_ms']:.0f} ms ->",
              f"{res0[2]['algorithmic_latency_ms']:.0f} ms")

    noisy, clean = (file_pairs(a.pairs, a.batch, a.sec) if a.pairs
                    else synthetic_pairs(a.batch, a.sec))
    print(f"      batch: {noisy.shape} @ 8 kHz, device={a.device}, loss domain={a.loss_domain}")

    model = model.to(a.device)
    loss_fn = W.TimeDomainLoss(st, a.loss_domain).to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    feats = W.batch_features(st, model, noisy, clean, device=a.device)

    def step():
        model.train()
        spec, erb, sfeat, cspec = feats
        enh = model(spec.clone(), erb, sfeat)[0]
        loss = loss_fn(enh, cspec)
        opt.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return loss.item(), gn.item()

    first = check("3. forward + loss + backward + optimizer step", step)
    if first is None:
        return 1
    print(f"      loss={first[0]:.4f} grad_norm={first[1]:.3f}")

    def overfit():
        losses = [first[0]] + [step()[0] for _ in range(a.steps)]
        print("      losses:", " ".join(f"{x:.4f}" for x in losses))
        assert losses[-1] < losses[0], "loss did not decrease"
    check(f"4. loss decreases over {a.steps} steps on one batch", overfit)

    model = model.to("cpu").eval()
    rtf = check("5. CPU real-time factor (1 thread, offline enhance on 8 kHz chain)",
                lambda: W.rtf_8k(model, st, seconds=10.0))
    if rtf is not None:
        print(f"      RTF={rtf:.3f}  ({1 / rtf:.1f}x real time; target > 5x)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
