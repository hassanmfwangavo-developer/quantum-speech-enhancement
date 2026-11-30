"""Offline ASR for WER measurement (faster-whisper, CPU int8 by default).

Results are cached on disk by audio hash + model + language, so re-running an
evaluation (e.g. adding one new system) doesn't re-transcribe raw audio.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly


class WhisperASR:
    def __init__(self, model: str = "small", device: str = "cpu", compute_type: str = "int8",
                 beam_size: int = 5, cache_path: str | None = None):
        from faster_whisper import WhisperModel

        self.model_name = model
        self.model = WhisperModel(model, device=device, compute_type=compute_type)
        self.beam_size = beam_size
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: dict[str, str] = {}
        if self.cache_path and self.cache_path.exists():
            self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))

    def _key(self, x8: np.ndarray, language: str | None) -> str:
        h = hashlib.sha1(np.ascontiguousarray(x8, dtype=np.float32).tobytes()).hexdigest()
        return f"v2|{self.model_name}|{language or 'auto'}|{self.beam_size}|{h}"

    def transcribe(self, x8: np.ndarray, language: str | None = None) -> str:
        k = self._key(x8, language)
        if k in self.cache:
            return self.cache[k]
        x16 = resample_poly(x8, 2, 1).astype(np.float32)
        # Keep faster-whisper's default temperature fallback + compression-ratio check:
        # with temperature=0 only, noisy clips fall into repetition loops ("please, please, ...")
        # that inflate WER > 1000% and make relative comparisons meaningless.
        segs, _ = self.model.transcribe(x16, language=language, beam_size=self.beam_size,
                                        vad_filter=False, condition_on_previous_text=False)
        text = " ".join(s.text.strip() for s in segs).strip()
        self.cache[k] = text
        return text

    def save(self):
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = str(self.cache_path) + ".tmp"
            Path(tmp).write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.cache_path)
