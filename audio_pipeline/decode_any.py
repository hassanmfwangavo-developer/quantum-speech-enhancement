"""Decode any audio (or video sound track) file into 8 kHz mono float32 for the pipeline.

The browser decodes common formats itself; this is the local fallback for formats browsers
can't read, typical of telephone recordings: AMR-NB/WB and 3GP (Android call recorders), GSM,
G.711 µ-law/A-law WAV, IMA ADPCM, WMA, AC3, AIFF/CAF, ...

Decoder order:
  1. PyAV (FFmpeg libraries bundled in the `av` wheel; optional dependency): any container
     and codec FFmpeg decodes; resampled to 8 kHz mono with FFmpeg's resampler.
  2. soundfile (libsndfile): WAV in all its codecs, FLAC, OGG, MP3, AIFF, AU, CAF, W64, ...;
     downmixed, then resampled with resample_poly.
Bytes are decoded in memory only; nothing is written to disk. The first audio stream is used.
"""
from __future__ import annotations

import io
from fractions import Fraction

import numpy as np

from .exceptions import AudioError

TEL_SR = 8000


def _resample(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == TEL_SR:
        return x
    from scipy.signal import resample_poly
    f = Fraction(TEL_SR, sr).limit_denominator(1000)
    return resample_poly(x, f.numerator, f.denominator)


# Headerless G.711 has no signature: only the file name says what it is (8 kHz mono by convention).
RAW_G711 = {"ul": "mulaw", "ulaw": "mulaw", "mulaw": "mulaw", "u8": "mulaw", "al": "alaw", "alaw": "alaw"}


def _with_pyav(data: bytes, max_samples: int, filename: str = "") -> np.ndarray:
    import av  # optional dependency
    raw = RAW_G711.get(filename.rsplit(".", 1)[-1].lower()) if "." in filename else None
    opts = {"format": raw, "options": {"sample_rate": "8000", "ch_layout": "mono"}} if raw else {}
    with av.open(io.BytesIO(data), mode="r", **opts) as container:
        streams = [s for s in container.streams if s.type == "audio"]
        if not streams:
            raise AudioError("No audio stream in this file")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=TEL_SR)
        parts, total = [], 0

        def take(frames):
            nonlocal total
            for f in frames:
                a = f.to_ndarray().reshape(-1)
                parts.append(a)
                total += a.size
                if total > max_samples:
                    raise AudioError(f"Audio is longer than {max_samples // TEL_SR} s")

        for frame in container.decode(streams[0]):
            take(resampler.resample(frame))
        take(resampler.resample(None))                                   # flush the resampler
    if not total:
        raise AudioError("The audio stream is empty")
    return (np.concatenate(parts).astype(np.float32) / 32768.0)


def _with_soundfile(data: bytes, max_samples: int, filename: str = "") -> np.ndarray:
    import soundfile as sf
    try:
        with sf.SoundFile(io.BytesIO(data)) as f:
            if f.frames > max_samples * f.samplerate / TEL_SR:
                raise AudioError(f"Audio is longer than {max_samples // TEL_SR} s")
            x, sr = f.read(dtype="float32", always_2d=True), f.samplerate
    except (RuntimeError, sf.LibsndfileError) as exc:
        raise AudioError(f"Unsupported or damaged audio file: {exc}") from exc
    if not len(x):
        raise AudioError("The audio stream is empty")
    return _resample(x.mean(axis=1), sr).astype(np.float32)


def decode_to_8k(data: bytes, max_seconds: float = 600.0, filename: str = "") -> tuple[np.ndarray, str]:
    """Returns (8 kHz mono float32 in [-1, 1], decoder name). Raises AudioError if undecodable.
    `filename` is only used to recognise headerless G.711 (.ul/.ulaw/.al/.alaw)."""
    if not data:
        raise AudioError("Empty file")
    max_samples = int(max_seconds * TEL_SR)
    errors = []
    for name, fn in (("ffmpeg", _with_pyav), ("libsndfile", _with_soundfile)):
        try:
            x = fn(data, max_samples, filename)
        except ImportError:
            errors.append(f"{name}: not installed")
            continue
        except AudioError as exc:
            if "longer than" in str(exc):
                raise
            errors.append(f"{name}: {exc}")
            continue
        except Exception as exc:                       # decoder-specific errors (av.error.*)
            errors.append(f"{name}: {type(exc).__name__}")
            continue
        if not np.isfinite(x).all():
            raise AudioError("Decoded audio contains invalid samples")
        return np.clip(x, -1.0, 1.0), name
    raise AudioError("Could not decode this audio file (" + "; ".join(errors) + ")")
