"""Telephone-channel simulation primitives.

All functions take/return float32 mono numpy arrays in [-1, 1].
Every degradation that must also be applied to the clean *target* (band-limit,
codec, packet loss) is a pure function of its inputs + explicit parameters, so the
same call can be made on noisy and clean signals to keep them aligned.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from fractions import Fraction
from functools import lru_cache

import numpy as np
from scipy.signal import butter, fftconvolve, resample_poly, sosfiltfilt

TEL_SR = 8000
EPS = 1e-10


# --------------------------------------------------------------------------- basics
def to_mono_float(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float32) / np.iinfo(x.dtype).max
    return x.astype(np.float32, copy=False)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32, copy=False)
    frac = Fraction(sr_out, sr_in)
    return resample_poly(x, frac.numerator, frac.denominator).astype(np.float32)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + EPS))


def active_rms(x: np.ndarray, sr: int, frame_ms: float = 20.0, top_db: float = 40.0) -> float:
    """RMS over frames within `top_db` of the loudest frame (ignores silences)."""
    n = max(1, int(sr * frame_ms / 1000))
    usable = len(x) // n * n
    if usable == 0:
        return rms(x)
    frames = x[:usable].reshape(-1, n)
    e = np.mean(frames.astype(np.float64) ** 2, axis=1) + EPS
    edb = 10 * np.log10(e)
    keep = edb > edb.max() - top_db
    return float(np.sqrt(e[keep].mean()))


def set_level_dbfs(x: np.ndarray, sr: int, level_dbfs: float) -> tuple[np.ndarray, float]:
    """Scale so active speech RMS equals `level_dbfs`. Returns (scaled, gain)."""
    g = 10 ** (level_dbfs / 20) / active_rms(x, sr)
    return (x * g).astype(np.float32), float(g)


def fit_length(x: np.ndarray, n: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Loop (if short) and crop (random offset if rng given) to exactly n samples."""
    if len(x) == 0:
        return np.zeros(n, np.float32)
    if len(x) < n:
        x = np.tile(x, int(np.ceil(n / len(x))))
    start = 0 if rng is None or len(x) == n else int(rng.integers(0, len(x) - n + 1))
    return x[start:start + n].astype(np.float32, copy=False)


# --------------------------------------------------------------------------- acoustics
def apply_rir(x: np.ndarray, rir: np.ndarray, sr: int,
              early_ms: float | None = None) -> np.ndarray:
    """Convolve with a room impulse response aligned on its direct-path peak.

    early_ms: if set, use only the first `early_ms` after the direct path
    (used to build a lightly-reverberant *target* so the model is not asked to
    fully de-reverberate).
    """
    rir = to_mono_float(rir)
    peak = int(np.argmax(np.abs(rir)))
    rir = rir[peak:]
    if early_ms is not None:
        rir = rir[: max(1, int(sr * early_ms / 1000))]
    rir = rir / (np.abs(rir[0]) + EPS)  # direct path at unit gain keeps level stable
    y = fftconvolve(x, rir)[: len(x)]
    return y.astype(np.float32)


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns (mixture, scaled_noise). SNR is computed on active speech RMS."""
    noise = fit_length(noise, len(speech))
    s = active_rms(speech, sr)
    n = rms(noise)
    noise = noise * (s / (n * 10 ** (snr_db / 20)))
    return (speech + noise).astype(np.float32), noise.astype(np.float32)


def hard_clip(x: np.ndarray, level: float) -> np.ndarray:
    return np.clip(x, -level, level).astype(np.float32)


# --------------------------------------------------------------------------- telephone band
@lru_cache(maxsize=16)
def _bandpass_sos(sr: int, low: float, high: float, order: int):
    return butter(order, [low, high], btype="bandpass", fs=sr, output="sos")


def telephone_bandpass(x: np.ndarray, sr: int, low: float = 300.0, high: float = 3400.0,
                       order: int = 4) -> np.ndarray:
    """Zero-phase band-pass (no delay, so noisy/clean stay sample-aligned)."""
    return sosfiltfilt(_bandpass_sos(sr, low, high, order), x).astype(np.float32)


# --------------------------------------------------------------------------- G.711 codecs
MU = 255.0
A = 87.6


def mulaw_roundtrip(x: np.ndarray) -> np.ndarray:
    """8-bit mu-law companding + quantisation (G.711 u-law approximation)."""
    x = np.clip(x, -1.0, 1.0)
    y = np.sign(x) * np.log1p(MU * np.abs(x)) / np.log1p(MU)
    q = np.round((y + 1) / 2 * 255) / 255 * 2 - 1
    return (np.sign(q) * np.expm1(np.abs(q) * np.log1p(MU)) / MU).astype(np.float32)


def alaw_roundtrip(x: np.ndarray) -> np.ndarray:
    """8-bit A-law companding + quantisation (G.711 A-law approximation)."""
    x = np.clip(x, -1.0, 1.0)
    ax = np.abs(x)
    lnA = 1 + np.log(A)
    y = np.where(ax < 1 / A, A * ax / lnA, (1 + np.log(np.maximum(A * ax, EPS))) / lnA)
    y = np.sign(x) * y
    q = np.round((y + 1) / 2 * 255) / 255 * 2 - 1
    aq = np.abs(q)
    out = np.where(aq < 1 / lnA, aq * lnA / A, np.exp(aq * lnA - 1) / A)
    return (np.sign(q) * out).astype(np.float32)


# --------------------------------------------------------------------------- AMR-NB (ffmpeg)
AMR_NB_BITRATES = (4750, 5150, 5900, 6700, 7400, 7950, 10200, 12200)


@lru_cache(maxsize=1)
def amr_available() -> bool:
    ff = shutil.which("ffmpeg")
    if not ff:
        return False
    try:
        out = subprocess.run([ff, "-hide_banner", "-encoders"], capture_output=True,
                             text=True, timeout=20).stdout
    except Exception:
        return False
    return "libopencore_amrnb" in out


def amr_nb_roundtrip(x: np.ndarray, bitrate: int = 12200) -> np.ndarray:
    """Encode/decode through AMR-NB with ffmpeg (8 kHz input). Requires ffmpeg
    built with libopencore_amrnb (standard on Colab/Ubuntu `apt install ffmpeg`)."""
    import soundfile as sf

    if not amr_available():
        raise RuntimeError("ffmpeg with libopencore_amrnb not available")
    if bitrate not in AMR_NB_BITRATES:
        raise ValueError(f"AMR-NB bitrate must be one of {AMR_NB_BITRATES}")
    with tempfile.TemporaryDirectory() as td:
        src, enc, dec = (os.path.join(td, n) for n in ("in.wav", "x.amr", "out.wav"))
        sf.write(src, np.clip(x, -1, 1), TEL_SR, subtype="PCM_16")
        common = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
        subprocess.run(common + ["-i", src, "-ar", "8000", "-ac", "1", "-c:a", "libopencore_amrnb",
                                 "-b:a", str(bitrate), enc], check=True)
        subprocess.run(common + ["-i", enc, "-ar", "8000", "-ac", "1", dec], check=True)
        y, _ = sf.read(dec, dtype="float32")
    return fit_length(to_mono_float(y), len(x))


def apply_codec(x: np.ndarray, codec: str, bitrate: int | None = None) -> np.ndarray:
    """x must be at 8 kHz. codec in {none, mulaw, alaw, amr_nb}."""
    if codec == "none":
        return x.astype(np.float32, copy=False)
    if codec == "mulaw":
        return mulaw_roundtrip(x)
    if codec == "alaw":
        return alaw_roundtrip(x)
    if codec == "amr_nb":
        return amr_nb_roundtrip(x, bitrate or 12200)
    raise ValueError(f"unknown codec {codec!r}")


# --------------------------------------------------------------------------- packet loss
def gilbert_elliott_mask(n_frames: int, loss_rate: float, mean_burst: float,
                         rng: np.random.Generator) -> np.ndarray:
    """Boolean array, True = frame lost. Two-state Markov chain with stationary
    loss probability `loss_rate` and mean burst length `mean_burst` frames."""
    lost = np.zeros(n_frames, dtype=bool)
    if loss_rate <= 0 or n_frames == 0:
        return lost
    loss_rate = min(loss_rate, 0.95)
    p_bg = 1.0 / max(mean_burst, 1.0)                 # bad -> good
    p_gb = loss_rate * p_bg / (1.0 - loss_rate)        # good -> bad
    bad = rng.random() < loss_rate
    u = rng.random(n_frames)
    for i in range(n_frames):
        lost[i] = bad
        bad = (u[i] >= p_bg) if bad else (u[i] < p_gb)
    return lost


def apply_packet_loss(x: np.ndarray, lost: np.ndarray, sr: int = TEL_SR,
                      frame_ms: float = 20.0, fade_ms: float = 1.0) -> np.ndarray:
    """Zero lost frames with short fades (avoids clicks). Apply the SAME mask to
    the clean target so the model never learns to invent speech."""
    n = int(sr * frame_ms / 1000)
    g = np.ones(len(x), np.float32)
    for i in np.flatnonzero(lost):
        g[i * n:(i + 1) * n] = 0.0
    f = int(sr * fade_ms / 1000)
    if f > 1:  # smooth gain edges
        k = np.hanning(2 * f + 1).astype(np.float32)
        k /= k.sum()
        g = np.convolve(np.pad(g, f, mode="edge"), k, mode="valid")  # edge pad: no fade at clip ends
    return (x * g).astype(np.float32)


def n_frames(n_samples: int, sr: int = TEL_SR, frame_ms: float = 20.0) -> int:
    return int(np.ceil(n_samples / (sr * frame_ms / 1000)))


# --------------------------------------------------------------------------- output
def to_pcm16(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, -1.0, 32767 / 32768) * 32768).round().astype(np.int16)
