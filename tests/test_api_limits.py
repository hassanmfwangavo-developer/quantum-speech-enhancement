"""Clip length and processing deadline are configurable (QUANTUM_MAX_SECONDS, QUANTUM_PROCESSING_TIMEOUT)."""
import io

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from api.main import create_app


def wav(seconds):
    buf = io.BytesIO(); sf.write(buf, np.zeros(int(8000 * seconds), np.float32), 8000, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def inspect(client, seconds):
    return client.post("/api/audio/inspect", files={"file": ("a.wav", wav(seconds), "audio/wav")}).status_code


def test_default_limit_is_180_seconds(monkeypatch):
    monkeypatch.delenv("QUANTUM_MAX_SECONDS", raising=False); monkeypatch.delenv("QUANTUM_PROCESSING_TIMEOUT", raising=False)
    with TestClient(create_app(model_provider=lambda: [])) as client:
        assert inspect(client, 179) == 200 and inspect(client, 181) == 422
        health = client.get("/api/health").json()
        assert health["max_seconds"] == 180 and health["processing_timeout_seconds"] == 20


def test_environment_raises_the_limits(monkeypatch):
    monkeypatch.setenv("QUANTUM_MAX_SECONDS", "300"); monkeypatch.setenv("QUANTUM_PROCESSING_TIMEOUT", "600")
    with TestClient(create_app(model_provider=lambda: [])) as client:
        assert inspect(client, 120) == 200 and inspect(client, 301) == 422
        assert client.get("/api/health").json()["processing_timeout_seconds"] == 600


def test_explicit_arguments_win_over_environment(monkeypatch):
    monkeypatch.setenv("QUANTUM_MAX_SECONDS", "300")
    with TestClient(create_app(model_provider=lambda: [], max_seconds=10)) as client:
        assert inspect(client, 11) == 422


def test_cleaning_deadline_grows_with_the_clip(monkeypatch):
    """A fixed 20 s deadline timed out on minute-long voice notes; it now scales with length."""
    from types import SimpleNamespace
    import api.resources as R
    seen = []
    real = R.ProcessingControl
    monkeypatch.setattr(R, "ProcessingControl", lambda t: seen.append(t) or real(t))
    run = lambda cfg, x, control: SimpleNamespace(audio=x, metadata={"fallback": False})
    with TestClient(create_app(model_provider=lambda: [], processor=run, processing_timeout=20)) as client:
        for seconds in (2, 60):
            r = client.post("/api/audio/enhance?model=passthrough", files={"file": ("a.wav", wav(seconds), "audio/wav")})
            assert r.status_code == 200, r.text
    assert seen[-2:] == [20, 90]      # max(20 s, 1.5 s per audio second)
