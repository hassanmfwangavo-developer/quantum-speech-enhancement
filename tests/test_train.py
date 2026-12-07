import csv
import glob
import math
import os

import numpy as np
import soundfile as sf

from training.finetune import train as TR


def test_eligible_rules():
    v = {"val_lag_ms": 0.0, "val_clean_pesq": 3.0}
    assert TR.eligible(v, 3.05, 2.0, 0.1)[0]
    assert not TR.eligible({**v, "val_lag_ms": 20.0}, 3.0, 2.0, 0.1)[0]          # delays speech
    assert not TR.eligible({**v, "val_clean_pesq": 2.8}, 3.0, 2.0, 0.1)[0]       # damages clean speech
    assert TR.better(1.0, 2.0, "min", 0) and not TR.better(2.0, 1.0, "min", 0)
    assert TR.better(3.0, 2.0, "max", 0) and not TR.better(float("nan"), 2.0, "max", 0)
    assert TR.better(1.0, math.inf, "min", 0)


def _pairs(d, n, seed):
    rng = np.random.default_rng(seed)
    (d / "noisy").mkdir(parents=True)
    (d / "clean").mkdir()
    t = np.arange(int(1.5 * 8000)) / 8000
    for i in range(n):
        f0 = 120 + 60 * rng.random() + 30 * np.sin(2 * np.pi * 0.8 * t)
        ph = 2 * np.pi * np.cumsum(f0) / 8000
        c = 0.2 * sum(np.sin(k * ph) / k for k in range(1, 15)) * np.clip(np.sin(2 * np.pi * 3 * t), 0, None)
        x = c + 0.05 * rng.standard_normal(len(t))
        sf.write(d / "noisy" / f"p{i}.wav", x.astype(np.float32), 8000, subtype="PCM_16")
        sf.write(d / "clean" / f"p{i}.wav", c.astype(np.float32), 8000, subtype="PCM_16")


def test_train_end_to_end_and_resume(tmp_path):
    _pairs(tmp_path / "train", 6, 0)
    _pairs(tmp_path / "dev", 2, 1)
    out = tmp_path / "model"
    args = ["--train", str(tmp_path / "train"), "--dev", str(tmp_path / "dev"), "--out", str(out),
            "--steps-per-epoch", "2", "--batch", "2", "--seg-sec", "1.0", "--warmup-steps", "1",
            "--workers", "0", "--val-metric-clips", "2", "--device", "cpu"]
    TR.main(args + ["--epochs", "1"])
    cps = sorted(os.path.basename(p) for p in glob.glob(str(out / "checkpoints" / "*")))
    assert "model_120.ckpt.best" in cps and "model_121.ckpt" in cps     # pre-trained kept as fallback
    assert (out / "config.ini").exists() and (out / "train_state.pt").exists()

    TR.main(args + ["--epochs", "2"])                                     # resumes, runs epoch 122 only
    rows = list(csv.DictReader(open(out / "train_log.csv")))
    assert [r["epoch"] for r in rows] == ["120", "121", "122"]
    assert rows[0]["best"].startswith("pretrained")

    # output dir loads as a normal DeepFilterNet model dir, via the evaluation system spec
    from training.eval.systems import parse_spec
    s = parse_spec(f"df:dir={out},name=ft")
    x = sf.read(tmp_path / "dev" / "noisy" / "p0.wav", dtype="float32")[0]
    assert len(s(x)) == len(x) and s.latency_ms == 40.0


def test_device_safe_enhance_matches_df_reference():
    """Our device-safe enhance must be numerically identical to df.enhance.enhance on CPU
    (on a GPU machine df's version breaks for CPU models; ours follows the model's device)."""
    import torch
    from df.enhance import enhance
    from training.finetune import dfwrap as W
    model, st, _ = W.load()
    model = model.to("cpu")
    x = torch.from_numpy((0.1 * np.random.default_rng(0).standard_normal(48000)).astype(np.float32))[None]
    for atten in (None, 15.0):
        ref = enhance(model, st, x.clone(), atten_lim_db=atten) if not torch.cuda.is_available() else None
        ours = W.enhance_device_safe(model, st, x.clone(), atten_lim_db=atten)
        assert ours.shape == x.shape
        if ref is not None:
            assert torch.allclose(ours, ref, atol=1e-6)


def test_lookahead0_out_dir_config(tmp_path):
    from training.finetune import dfwrap as W
    TR.prepare_out_dir(W.base_model_dir(), tmp_path / "m", lookahead0=True)
    txt = (tmp_path / "m" / "config.ini").read_text()
    assert "df_lookahead = 0" in txt and "conv_lookahead = 0" in txt
