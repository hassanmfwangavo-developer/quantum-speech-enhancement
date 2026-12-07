import csv
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from training.data import build_manifest
from training.simulate import mix
from training.simulate import telephony as T

SR = 16000


def fake_speech(sec=4.0, sr=SR, seed=0):
    """Harmonic 'voice' with syllable-rate envelope and pauses."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sec * sr)) / sr
    f0 = 140 + 20 * np.sin(2 * np.pi * 0.5 * t)
    ph = 2 * np.pi * np.cumsum(f0) / sr
    x = sum(np.sin(k * ph) / k for k in range(1, 15))
    env = np.clip(np.sin(2 * np.pi * 4 * t), 0, None) * (np.sin(2 * np.pi * 0.4 * t) > -0.3)
    return (0.3 * x * env + 1e-4 * rng.standard_normal(len(t))).astype(np.float32)


def spectral_energy_frac(x, sr, lo, hi):
    X = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return X[(f >= lo) & (f <= hi)].sum() / X.sum()


def test_resample_roundtrip_length():
    x = fake_speech()
    y = T.resample(T.resample(x, SR, 8000), 8000, SR)
    assert abs(len(y) - len(x)) <= 1


def test_mix_at_snr_hits_target():
    s = fake_speech()
    n = np.random.default_rng(1).standard_normal(len(s)).astype(np.float32)
    for snr in (-5, 0, 10, 20):
        _, scaled = T.mix_at_snr(s, n, snr, SR)
        got = 20 * np.log10(T.active_rms(s, SR) / T.rms(scaled))
        assert got == pytest.approx(snr, abs=0.05)


def test_bandpass_removes_out_of_band():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(SR * 2).astype(np.float32)
    y = T.telephone_bandpass(x, SR)
    assert spectral_energy_frac(y, SR, 300, 3400) > 0.97


@pytest.mark.parametrize("fn", [T.mulaw_roundtrip, T.alaw_roundtrip])
def test_g711_roundtrip_quality(fn):
    x = fake_speech()
    y = fn(x)
    assert y.shape == x.shape and y.dtype == np.float32
    snr = 10 * np.log10(np.sum(x ** 2) / np.sum((x - y) ** 2))
    assert 25 < snr < 50          # 8-bit companding: ~35-40 dB SQNR
    assert len(np.unique(fn(np.linspace(-1, 1, 10000)))) <= 256


def test_gilbert_elliott_rate_and_bursts():
    rng = np.random.default_rng(3)
    m = T.gilbert_elliott_mask(200_000, 0.05, 3.0, rng)
    assert m.mean() == pytest.approx(0.05, abs=0.005)
    # mean burst length
    edges = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    bursts = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    assert bursts.mean() == pytest.approx(3.0, rel=0.1)
    assert not T.gilbert_elliott_mask(100, 0.0, 2, rng).any()


def test_packet_loss_zeroes_frames():
    x = np.ones(8000, np.float32)
    mask = np.zeros(T.n_frames(8000), bool)
    mask[10] = True
    y = T.apply_packet_loss(x, mask, fade_ms=1)
    assert np.allclose(y[160 * 10 + 10: 160 * 11 - 10], 0)
    assert np.allclose(y[:1500], 1)


def test_simulate_pair_alignment_and_target_is_clean():
    cfg = yaml.safe_load(Path("training/simulate/configs/sim_v1.yaml").read_text())
    rng = np.random.default_rng(4)
    s = fake_speech(6)
    noise = [np.random.default_rng(5).standard_normal(SR * 8).astype(np.float32)] * 2
    p = mix.sample_params(cfg, rng)
    p.update(segment_sec=5.0, snr_db=0.0, use_rir=False, clip=False, codec="mulaw",
             loss_rate=0.05, mean_burst=2.0)
    noisy, clean = mix.simulate_pair(s, noise, None, p, cfg, rng)
    assert len(noisy) == len(clean) == 5 * 8000
    assert np.abs(noisy).max() <= 1 and np.abs(clean).max() <= 1
    # clean target must not contain the noise: residual (noisy - clean) is ~ the noise
    resid = noisy - clean
    assert T.rms(resid) > 0.5 * T.rms(clean)            # 0 dB SNR before band-limit
    # dropped frames are silent in BOTH signals
    lost = clean.reshape(-1, 160)
    silent_clean = np.abs(lost).max(1) < 1e-3
    silent_noisy = np.abs(noisy.reshape(-1, 160)).max(1) < 1e-3
    assert np.array_equal(silent_noisy, silent_clean & silent_noisy)
    assert silent_noisy.sum() >= 1


def test_end_to_end_manifest_and_generation(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    for sub, n in (("speech", 6), ("noise", 6), ("rir", 3)):
        (raw / sub).mkdir(parents=True)
        for i in range(n):
            if sub == "speech":
                x, sr = fake_speech(4, 48000, i), 48000
            elif sub == "noise":
                x, sr = 0.1 * np.random.default_rng(i).standard_normal(44100 * 5), 44100
            else:
                sr = 16000
                t = np.arange(4000) / sr
                x = np.random.default_rng(i).standard_normal(4000) * np.exp(-t / 0.08)
                x[0] = 3.0
            sf.write(raw / sub / f"{sub}{i}.wav", x.astype(np.float32), sr)

    man = tmp_path / "manifests"
    for sub in ("speech", "noise", "rir"):
        # dev_frac 0.5 so tiny sets produce both splits
        build_manifest.main(["dir", "--dir", str(raw / sub), "--source", sub,
                             "--audio-root", str(raw), "--dev-frac", "0.5",
                             "--out", str(man / f"{sub}.csv")])
        rows = list(csv.DictReader(open(man / f"{sub}.csv")))
        if not {"train", "dev"} <= {r["split"] for r in rows}:   # force both splits
            rows[0]["split"], rows[-1]["split"] = "train", "dev"
            build_manifest.write(rows, str(man / f"{sub}.csv"))

    cfg = yaml.safe_load(Path("training/simulate/configs/sim_v1.yaml").read_text())
    cfg.update(out_root=str(tmp_path / "sim"), audio_root=str(raw),
               manifests={k: str(man / f"{k}.csv") for k in ("speech", "noise", "rir")})
    cfg["p_rir"] = 1.0
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    mix.main(["--config", str(cfg_path), "--split", "train", "--limit", "4", "--workers", "1"])
    mix.main(["--config", str(cfg_path), "--split", "train", "--limit", "4", "--workers", "1"])  # resume
    out = tmp_path / "sim" / "train"
    meta = list(csv.DictReader(open(out / "meta.csv")))
    assert len(meta) == 4
    for r in meta:
        n, sr_n = sf.read(out / "noisy" / f"{r['id']}.wav")
        c, sr_c = sf.read(out / "clean" / f"{r['id']}.wav")
        assert sr_n == sr_c == 8000 and len(n) == len(c)
        assert sf.info(out / "noisy" / f"{r['id']}.wav").subtype == "PCM_16"
    # determinism: same seed -> same audio
    before = sf.read(out / "noisy" / "train_000000.wav")[0]
    (out / "noisy" / "train_000000.wav").unlink()
    mix.main(["--config", str(cfg_path), "--split", "train", "--limit", "1", "--workers", "1"])
    assert np.array_equal(before, sf.read(out / "noisy" / "train_000000.wav")[0])
