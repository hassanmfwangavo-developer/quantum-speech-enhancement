"""Offline speech recognition for the dashboard's before/after comparison.

faster-whisper on the CPU, loaded lazily on first use and never downloaded at
runtime (``local_files_only``). Transcripts are returned to the caller only:
they are not logged, cached or written anywhere.

Configuration (environment):
  QUANTUM_ASR_MODEL    faster-whisper size from the local Hugging Face cache
                       (tiny/base/small/medium/large-v3) or a local CTranslate2
                       model folder. Default: medium (cached on the demo laptop;
                       the dev evaluation used small).
  QUANTUM_ASR_THREADS  CPU threads for decoding. Default: CPU count - 2, at most 8
                       (medium: 8 threads ran 2.3x faster than 4 on the demo laptop).
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from audio_pipeline.exceptions import ModelUnavailable

SAMPLE_RATE = 8000          # API audio is 8 kHz mono (Contract 1.1)
WHISPER_RATE = 16000
LANGUAGES = ("auto", "sw", "en")
# temperature: Whisper re-decodes a window at higher temperatures when the text looks like a loop.
# The default ladder has 6 steps; 3 keeps that guard but halves the worst case on a slow CPU.
# Same settings for before and after.
SETTINGS = {"vad_filter": False, "condition_on_previous_text": False, "temperature": [0.0, 0.2, 0.4]}


def pick_language(model, x16: np.ndarray) -> tuple[str, float]:
    """Auto-detect restricted to the languages the app supports (Swahili, English).

    Whisper's own detection chooses among ~100 languages and, on noisy 8 kHz calls, often
    picks a wrong one (e.g. Persian or Yoruba for Swahili). Here only sw and en compete;
    the returned probability is sw's or en's share of their combined score."""
    _, _, scores = model.detect_language(x16)
    scores = dict(scores)
    sw, en = float(scores.get("sw", 0.0)), float(scores.get("en", 0.0))
    total = sw + en
    if total <= 0:
        return "sw", 0.5
    return ("sw", sw / total) if sw >= en else ("en", en / total)


def default_threads() -> int:
    return max(1, min(8, (os.cpu_count() or 4) - 2))


class Transcriber:
    def __init__(self, model: str | None = None, threads: int | None = None, beam_size: int = 5):
        self.model_name = model or os.getenv("QUANTUM_ASR_MODEL", "medium")
        self.threads = threads or int(os.getenv("QUANTUM_ASR_THREADS", str(default_threads())))
        self.beam_size = beam_size
        self._model = None
        self._lock = threading.Lock()

    def status(self) -> dict:
        """Cheap readiness check: is the model on disk? Does not load it."""
        info = {"model": self.model_name, "loaded": self._model is not None, "ready": False}
        try:
            self._resolve()
            info["ready"] = True
        except ModelUnavailable as exc:
            info["detail"] = str(exc)
        return info

    def _resolve(self) -> str:
        try:
            from faster_whisper.utils import download_model
        except ImportError as exc:
            raise ModelUnavailable("faster-whisper is not installed (pip install faster-whisper)") from exc
        if Path(self.model_name).is_dir():
            return self.model_name
        missing = ModelUnavailable(
            f"ASR model '{self.model_name}' is not available offline. Download it once before the "
            "demo, or set QUANTUM_ASR_MODEL to a cached size or a local model folder.")
        try:
            folder = download_model(self.model_name, local_files_only=True)
        except Exception as exc:  # not in the local cache; never download at runtime
            raise missing from exc
        if not (Path(folder) / "model.bin").exists():  # e.g. only the README was cached
            raise missing
        return folder

    def _load(self):
        with self._lock:
            if self._model is None:
                from faster_whisper import WhisperModel
                self._model = WhisperModel(self._resolve(), device="cpu", compute_type="int8",
                                           cpu_threads=self.threads, num_workers=1, local_files_only=True)
            return self._model

    def transcribe(self, samples: np.ndarray, language: str = "auto", control=None) -> dict:
        """Transcribe 8 kHz float audio. `control` (ProcessingControl) is checked between segments."""
        if language not in LANGUAGES:
            raise ValueError(f"language must be one of {LANGUAGES}")
        model = self._load()
        x16 = resample_poly(np.asarray(samples, dtype=np.float32), WHISPER_RATE // SAMPLE_RATE, 1).astype(np.float32)
        start = time.perf_counter()
        probability = None
        if language == "auto":
            language, probability = pick_language(model, x16)
        segments, info = model.transcribe(x16, language=language, beam_size=self.beam_size, **SETTINGS)
        parts = []
        for segment in segments:  # decoding happens lazily, segment by segment
            if control is not None:
                control.check()
            parts.append(segment.text.strip())
        return {"text": " ".join(p for p in parts if p).strip(),
                "language": info.language,
                "language_probability": round(float(info.language_probability if probability is None else probability), 3),
                "duration_s": round(len(samples) / SAMPLE_RATE, 2), "audio_seconds": round(len(samples) / SAMPLE_RATE, 2),
                "model": self.model_name, "seconds": round(time.perf_counter() - start, 2)}
