"""HTTP client for the running Quantum Voice service (api/main.py, Contract 1.1).

It calls the same endpoints, in the same order, as the dashboard does: enhance an
8 kHz mono PCM16 WAV, download the cleaned audio, then send the original and the
cleaned audio to /api/audio/transcribe in a single call. Measurements made through
this client therefore cover the integrated live pipeline (ingestion, streaming
model, fallback logic, result store, ASR service), not an offline re-implementation.

Transcripts are returned to the caller only; nothing here logs or stores them.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import httpx
import numpy as np

from audio_pipeline.ingestion import wav_bytes, read_wav


@dataclass
class Enhanced:
    audio: bytes            # cleaned 8 kHz PCM16 WAV, exactly as served to the dashboard
    metadata: dict
    request_seconds: float  # enhance POST + result GET, wall clock seen by the client

    @property
    def fell_back(self) -> bool:
        return bool(self.metadata.get("fallback")) or self.metadata.get("status") == "fallback"


class LiveService:
    def __init__(self, base_url: str = "http://127.0.0.1:8000", client: httpx.Client | None = None,
                 timeout: float = 300.0, busy_wait: float = 180.0):
        self.base_url = base_url.rstrip("/")
        self.busy_wait = busy_wait
        self.busy_retries = 0
        self.http = client or httpx.Client(base_url=self.base_url, timeout=timeout)

    def close(self):
        self.http.close()

    def _post(self, path: str, **kw) -> httpx.Response:
        """POST, waiting while the service's single processing slot is busy (HTTP 429), e.g.
        because someone is using the dashboard. Waiting time is not counted in the timings
        callers take around a successful request."""
        deadline = time.monotonic() + self.busy_wait
        while True:
            self.attempt_started = time.perf_counter()
            r = self.http.post(path, **kw)
            if r.status_code != 429 or time.monotonic() > deadline:
                return self._check(r)
            self.busy_retries += 1
            time.sleep(1.0)

    def _check(self, r: httpx.Response) -> httpx.Response:
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail")
            except Exception:
                detail = r.text[:200]
            raise RuntimeError(f"{r.request.method} {r.request.url.path} -> HTTP {r.status_code}: {detail}")
        return r

    def health(self) -> dict:
        return self._check(self.http.get("/api/health")).json()

    def models(self) -> list[dict]:
        return self._check(self.http.get("/api/models")).json()["models"]

    def require_model(self, model: str) -> dict:
        """Fail early (not silently fall back) if the service can't run `model`."""
        for m in self.models():
            if m.get("name") == model:
                if not m.get("ready"):
                    raise RuntimeError(f"model '{model}' is not ready on the service: {m.get('detail') or m}")
                return m
        raise RuntimeError(f"model '{model}' is not offered by the service")

    def enhance(self, wav: bytes, model: str, wet: float) -> Enhanced:
        r = self._post("/api/audio/enhance", params={"model": model, "wet": wet},
                       files={"file": ("call.wav", wav, "audio/wav")})
        t0 = self.attempt_started
        body = r.json()
        audio = self._check(self.http.get(body["audio_url"])).content
        return Enhanced(audio, body["metadata"], time.perf_counter() - t0)

    def transcribe(self, before: bytes, after: bytes | None, language: str = "auto") -> tuple[dict, float]:
        files = {"before": ("before.wav", before, "audio/wav")}
        if after is not None:
            files["after"] = ("after.wav", after, "audio/wav")
        r = self._post("/api/audio/transcribe", params={"language": language}, files=files)
        return r.json(), time.perf_counter() - self.attempt_started


def to_api_wav(samples: np.ndarray) -> bytes:
    """8 kHz float mono -> the 8 kHz mono PCM16 WAV the API accepts (what the dashboard uploads)."""
    return wav_bytes(np.asarray(samples, dtype=np.float32))


def wav_seconds(wav: bytes) -> float:
    return len(read_wav(wav).samples) / 8000
