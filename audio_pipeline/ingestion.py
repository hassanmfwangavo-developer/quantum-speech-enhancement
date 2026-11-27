"""Bounded WAV/PCM ingestion; no FFmpeg dependency."""
from dataclasses import dataclass, asdict
from io import BytesIO
from pathlib import Path
import wave
import numpy as np
from .config import PipelineConfig
from .exceptions import AudioError


@dataclass
class Audio:
    samples: np.ndarray
    sample_rate: int
    metadata: dict
    warnings: list[str]


def pcm_to_float(pcm: bytes) -> np.ndarray:
    if len(pcm) % 2:
        raise AudioError("PCM bytes must contain complete little-endian int16 samples")
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def float_to_pcm(samples: np.ndarray) -> bytes:
    x = np.asarray(samples)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise AudioError("Output must be finite mono audio")
    return np.clip(np.rint(x * 32768), -32768, 32767).astype("<i2").tobytes()


def validate_array(samples, sample_rate=8000, config=None) -> Audio:
    cfg = config or PipelineConfig()
    x = np.asarray(samples)
    if isinstance(sample_rate, bool) or sample_rate not in (8000, 16000, 48000):
        raise AudioError("Supported sample rates: 8000, 16000, 48000 Hz")
    if x.ndim not in (1, 2) or (x.ndim == 2 and x.shape[1] not in (1, 2)):
        raise AudioError("Expected mono [samples] or conversion-mode [samples,1|2]")
    if cfg.strict and (sample_rate != 8000 or x.ndim != 1):
        raise AudioError("Strict telephone mode requires mono 8000 Hz")
    if not len(x) or len(x) > int(cfg.max_seconds * sample_rate):
        raise AudioError("Empty audio or duration exceeds configured maximum")
    if x.nbytes > cfg.max_bytes:
        raise AudioError("Array exceeds configured byte limit")
    if x.dtype == np.int16:
        y = x.astype(np.float32) / 32768.0
    elif x.dtype.kind == "f":
        if not np.isfinite(x).all() or np.any(np.abs(x) > 1.0):
            raise AudioError("Float audio must be finite and normalized to [-1,1]")
        y = x.astype(np.float32, copy=False)
    else:
        raise AudioError("Array dtype must be int16 or normalized floating point")
    warnings = []
    if y.ndim == 2:
        y = y.mean(axis=1)
        warnings.append("Downmixed channels in conversion mode")
    if np.max(np.abs(y)) < 1e-5:
        warnings.append("Silence or near silence")
    if np.any(np.abs(y) >= 32767 / 32768):
        warnings.append("Input contains full-scale samples; possible clipping")
    return Audio(y, sample_rate, {"sample_rate":sample_rate,"channels":1,"sample_count":len(y),
                  "duration_seconds":len(y)/sample_rate,"dtype":str(x.dtype)}, warnings)


def read_wav(source, config=None) -> Audio:
    cfg = config or PipelineConfig()
    if isinstance(source, (bytes, bytearray)):
        if len(source) > cfg.max_bytes:
            raise AudioError("WAV exceeds configured byte limit")
        stream = BytesIO(source)
    else:
        p = Path(source)
        if not p.is_file():
            raise AudioError(f"Audio file does not exist: {p}")
        if p.suffix.lower() != ".wav":
            raise AudioError("Only PCM WAV files are supported")
        if p.stat().st_size > cfg.max_bytes:
            raise AudioError("WAV exceeds configured byte limit")
        stream = str(p)
    try:
        with wave.open(stream, "rb") as wav:
            channels, width, sr, count = wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()
            if channels not in (1, 2) or sr not in (8000, 16000, 48000):
                raise AudioError("Unsupported channel count or sample rate")
            if cfg.strict and (channels != 1 or width != 2 or sr != 8000):
                raise AudioError("Strict mode requires mono 8000 Hz 16-bit PCM WAV")
            if width not in (1, 2, 3, 4) or wav.getcomptype() != "NONE":
                raise AudioError("Only uncompressed integer PCM WAV is supported")
            if not count or count > cfg.max_seconds * sr or count * channels * width > cfg.max_bytes:
                raise AudioError("Empty WAV or declared duration/size exceeds limit")
            raw = wav.readframes(count)
            if len(raw) != count * channels * width:
                raise AudioError("Truncated WAV data")
    except (wave.Error, EOFError, OSError) as exc:
        raise AudioError(f"Invalid PCM WAV: {exc}") from exc
    if width == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | b[:, 1] << 8 | b[:, 2] << 16
        x = ((v ^ 0x800000) - 0x800000).astype(np.float32) / 8388608
    else:
        x = np.frombuffer(raw, dtype="<i2" if width == 2 else "<i4")
        if width == 4:
            x = x.astype(np.float64) / 2147483648
    if channels == 2:
        x = x.reshape(-1, 2)
    result = validate_array(x, sr, cfg)
    result.metadata.update({"channels":channels,"bit_depth":width*8,"format":"PCM WAV"})
    return result


def wav_bytes(samples, sample_rate=8000) -> bytes:
    buf = BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        wav.writeframes(float_to_pcm(samples))
    return buf.getvalue()


def write_wav(path, samples, sample_rate=8000):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(wav_bytes(samples, sample_rate))
