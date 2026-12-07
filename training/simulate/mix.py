"""Generate (noisy, clean) 8 kHz telephone training pairs from manifests.

Usage:
    python -m training.simulate.mix --config training/simulate/configs/sim_v1.yaml --split train
    python -m training.simulate.mix --config ... --split dev --limit 20     # quick listen test

Each pair i is generated from seed (cfg.seed, split, i), so any single pair can be
regenerated exactly and runs can be resumed (existing files are skipped).

Output layout:
    <out_root>/<split>/noisy/<id>.wav
    <out_root>/<split>/clean/<id>.wav
    <out_root>/<split>/meta.csv        (every sampled parameter per pair)
"""
from __future__ import annotations

import argparse
import csv
import os
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from . import telephony as T

SPLIT_IDS = {"train": 0, "dev": 1, "test": 2}


# --------------------------------------------------------------------------- manifests
def read_manifest(path: str | os.PathLike, split: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("split", split) == split]
    if not rows:
        raise ValueError(f"no rows with split={split!r} in {path}")
    return rows


def load_audio(path: str, sr: int, rng: np.random.Generator | None = None,
               max_sec: float | None = None) -> np.ndarray:
    """Load mono float audio resampled to sr. For long files, read a random excerpt."""
    info = sf.info(path)
    start, frames = 0, -1
    if max_sec and rng is not None and info.frames > int(max_sec * info.samplerate):
        frames = int(max_sec * info.samplerate)
        start = int(rng.integers(0, info.frames - frames))
    x, file_sr = sf.read(path, start=start, frames=frames, dtype="float32", always_2d=False)
    return T.resample(T.to_mono_float(x), file_sr, sr)


def trim_silence(x: np.ndarray, sr: int, top_db: float = 35.0, pad_ms: float = 150) -> np.ndarray:
    n = int(sr * 0.02)
    if len(x) < 2 * n:
        return x
    e = np.convolve(x.astype(np.float64) ** 2, np.ones(n) / n, mode="same") + 1e-10
    edb = 10 * np.log10(e)
    idx = np.flatnonzero(edb > edb.max() - top_db)
    pad = int(sr * pad_ms / 1000)
    return x[max(0, idx[0] - pad): idx[-1] + pad]


# --------------------------------------------------------------------------- parameters
def _u(rng, lo_hi):
    lo, hi = lo_hi
    return float(rng.uniform(lo, hi))


def sample_params(cfg: dict, rng: np.random.Generator) -> dict:
    codecs = cfg["codec"]["weights"]
    names = list(codecs)
    w = np.array([codecs[k] for k in names], dtype=float)
    codec = str(rng.choice(names, p=w / w.sum()))
    if codec == "amr_nb" and not T.amr_available():
        codec = cfg["codec"].get("amr_fallback", "mulaw")
    pl = cfg["packet_loss"]
    use_pl = rng.random() < pl["p"]
    return {
        "segment_sec": _u(rng, cfg["segment_sec"]),
        "level_dbfs": _u(rng, cfg["level_dbfs"]),
        "snr_db": _u(rng, cfg["snr_db"]),
        "second_noise": bool(rng.random() < cfg["p_second_noise"]),
        "second_noise_rel_db": _u(rng, cfg["second_noise_rel_db"]),
        "use_rir": bool(rng.random() < cfg["p_rir"]),
        "clip": bool(rng.random() < cfg["p_clip"]),
        "clip_level": _u(rng, cfg["clip_level"]),
        "bandpass": bool(rng.random() < cfg["bandpass"]["p"]),
        "codec": codec,
        "amr_bitrate": int(rng.choice(cfg["codec"]["amr_bitrates"])),
        "loss_rate": _u(rng, pl["loss_rate"]) if use_pl else 0.0,
        "mean_burst": _u(rng, pl["mean_burst_frames"]),
    }


# --------------------------------------------------------------------------- one pair
def simulate_pair(speech: np.ndarray, noises: list[np.ndarray], rir: np.ndarray | None,
                  p: dict, cfg: dict, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """speech/noises/rir at cfg.work_sr. Returns (noisy, clean) at 8 kHz, same length."""
    sr = cfg["work_sr"]
    n = int(p["segment_sec"] * sr)
    speech = T.fit_length(speech, n, rng) if len(speech) >= n else np.pad(speech, (0, n - len(speech)))

    # 1. room acoustics: noisy path gets full RIR, target gets early part only
    if p["use_rir"] and rir is not None:
        rev = T.apply_rir(speech, rir, sr)
        tgt = T.apply_rir(speech, rir, sr, early_ms=cfg["target_early_reverb_ms"])
    else:
        rev = tgt = speech

    # 2. level (same gain for both paths so they stay comparable)
    rev, g = T.set_level_dbfs(rev, sr, p["level_dbfs"])
    tgt = (tgt * g).astype(np.float32)

    # 3. noise
    noisy, _ = T.mix_at_snr(rev, noises[0], p["snr_db"], sr)
    if p["second_noise"] and len(noises) > 1:
        _, n2 = T.mix_at_snr(rev, noises[1], p["snr_db"] - p["second_noise_rel_db"], sr)
        noisy = noisy + n2

    # 4. ADC clipping on the noisy path only (a degradation, not part of the target)
    if p["clip"]:
        noisy = T.hard_clip(noisy, p["clip_level"] * np.abs(noisy).max())

    # 5. telephone band + 8 kHz
    out = []
    for x in (noisy, tgt):
        if p["bandpass"]:
            x = T.telephone_bandpass(x, sr, cfg["bandpass"]["low"], cfg["bandpass"]["high"])
        out.append(T.resample(x, sr, T.TEL_SR))
    noisy, tgt = out

    # headroom: one common scale so the codec doesn't hard-clip either signal
    peak = max(np.abs(noisy).max(), np.abs(tgt).max(), 1e-6)
    if peak > 0.98:
        noisy, tgt = noisy * (0.98 / peak), tgt * (0.98 / peak)

    # 6. codec (identical on both)
    noisy = T.apply_codec(noisy, p["codec"], p["amr_bitrate"])
    tgt = T.apply_codec(tgt, p["codec"], p["amr_bitrate"])

    # 7. packet loss (identical mask on both)
    if p["loss_rate"] > 0:
        fm = cfg["packet_loss"]["frame_ms"]
        mask = T.gilbert_elliott_mask(T.n_frames(len(noisy), T.TEL_SR, fm), p["loss_rate"],
                                      p["mean_burst"], rng)
        p["frames_lost"] = int(mask.sum())
        noisy = T.apply_packet_loss(noisy, mask, T.TEL_SR, fm, cfg["packet_loss"]["fade_ms"])
        tgt = T.apply_packet_loss(tgt, mask, T.TEL_SR, fm, cfg["packet_loss"]["fade_ms"])
    return noisy.astype(np.float32), tgt.astype(np.float32)


# --------------------------------------------------------------------------- driver
_STATE: dict = {}


def _init_worker(cfg: dict, split: str):
    base = Path(cfg.get("_base_dir", "."))
    m = cfg["manifests"]
    _STATE.update(cfg=cfg, split=split,
                  speech=read_manifest(base / m["speech"], split),
                  noise=read_manifest(base / m["noise"], split),
                  rir=read_manifest(base / m["rir"], split) if m.get("rir") else [])
    w = np.array([float(r.get("weight") or 1.0) for r in _STATE["noise"]])
    _STATE["noise_p"] = w / w.sum()   # manifest `weight`: e.g. up-weight scarce QI local noise


def _resolve(row: dict) -> str:
    root = _STATE["cfg"].get("audio_root")
    return row["path"] if root is None or os.path.isabs(row["path"]) else os.path.join(root, row["path"])


def _make_one(i: int) -> dict | None:
    cfg, split = _STATE["cfg"], _STATE["split"]
    out = Path(cfg["out_root"]) / split
    uid = f"{split}_{i:06d}"
    fn, fc = out / "noisy" / f"{uid}.wav", out / "clean" / f"{uid}.wav"
    if fn.exists() and fc.exists():
        return None
    seed = zlib.crc32(f"{cfg['seed']}/{split}/{i}".encode())
    rng = np.random.default_rng(seed)
    sr = cfg["work_sr"]
    p = sample_params(cfg, rng)

    srow = _STATE["speech"][int(rng.integers(len(_STATE["speech"])))]
    speech = trim_silence(load_audio(_resolve(srow), sr), sr)
    if split in cfg.get("full_utterance_splits", []):   # whole utterance -> transcript stays valid
        p["segment_sec"] = len(speech) / sr
    complete = len(speech) <= int(p["segment_sec"] * sr)
    nrows = [_STATE["noise"][int(rng.choice(len(_STATE["noise"]), p=_STATE["noise_p"]))] for _ in range(2)]
    noises = [load_audio(_resolve(r), sr, rng, max_sec=p["segment_sec"] + 1) for r in nrows]
    rrow = _STATE["rir"][int(rng.integers(len(_STATE["rir"])))] if _STATE["rir"] else None
    rir = load_audio(_resolve(rrow), sr) if (rrow and p["use_rir"]) else None

    noisy, clean = simulate_pair(speech, noises, rir, p, cfg, rng)
    sf.write(fn, T.to_pcm16(noisy), T.TEL_SR, subtype="PCM_16")
    sf.write(fc, T.to_pcm16(clean), T.TEL_SR, subtype="PCM_16")
    return {"id": uid, "seed": seed, "speech": srow["path"],
            "speaker": srow.get("speaker", ""), "lang": srow.get("lang", ""),
            "transcript": srow.get("text", "") if complete else "",
            "noise1": nrows[0]["path"], "noise2": nrows[1]["path"] if p["second_noise"] else "",
            "rir": rrow["path"] if (rrow and p["use_rir"]) else "", **p}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="train", choices=list(SPLIT_IDS))
    ap.add_argument("--limit", type=int, help="generate only the first N pairs")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)

    with open(a.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("_base_dir", ".")
    n = a.limit or cfg["splits"][a.split]["n"]
    out = Path(cfg["out_root"]) / a.split
    (out / "noisy").mkdir(parents=True, exist_ok=True)
    (out / "clean").mkdir(parents=True, exist_ok=True)

    rows = []
    if a.workers <= 1:
        _init_worker(cfg, a.split)
        rows = [_make_one(i) for i in range(n)]
    else:
        with ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(cfg, a.split)) as ex:
            rows = list(ex.map(_make_one, range(n), chunksize=8))
    rows = [r for r in rows if r]

    meta = out / "meta.csv"
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        new = not meta.exists()
        with open(meta, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerows(rows)
    print(f"{a.split}: wrote {len(rows)} new pairs ({n - len(rows)} already existed) -> {out}")


if __name__ == "__main__":
    main()
