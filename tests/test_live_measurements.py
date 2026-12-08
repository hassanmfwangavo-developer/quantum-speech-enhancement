"""Live-pipeline WER and demo-machine timing, driven through the real FastAPI app
(fake enhancer and fake Whisper, so the tests are fast and deterministic)."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import measure_demo_machine as D  # noqa: E402
import measure_live_wer as W  # noqa: E402
from api.main import create_app  # noqa: E402
from evaluation.live_client import LiveService  # noqa: E402

MODELS = [{"name": "deepfilter_runb", "ready": True}, {"name": "rnnoise", "ready": False}]


class LoudnessASR:
    """'Hears' a dropped word while the audio is loud (= noisy), the full sentence once it
    is quieter (= cleaned), so raw and cleaned WER are known exactly."""
    model_name = "fake"

    def status(self): return {"model": "fake", "loaded": True, "ready": True}

    def transcribe(self, samples, language="auto", control=None):
        loud = float(np.max(np.abs(samples))) > 0.3
        return {"text": "moja tatu" if loud else "moja mbili tatu", "language": language,
                "language_probability": 1.0, "duration_s": len(samples) / 8000}


def processor(fallback=False):
    def run(cfg, x, control):
        y = x if fallback else x * 0.5
        return SimpleNamespace(audio=y.astype(np.float32), metadata={
            "fallback": fallback, "status": "fallback" if fallback else "ok", "throughput_x": 4.0,
            "model": {"name": cfg.model}})
    return run


@pytest.fixture
def live(monkeypatch):
    """Patch both scripts so LiveService(url) talks to an in-process app."""
    def make(fallback=False):
        app = create_app(transcriber=LoudnessASR(), model_provider=lambda: MODELS, processor=processor(fallback))
        client = TestClient(app).__enter__()
        factory = lambda *a, **k: LiveService(client=client)
        monkeypatch.setattr(W, "LiveService", factory)
        monkeypatch.setattr(D, "LiveService", factory)
        return client
    return make


def dev_set(root: Path, n=3) -> Path:
    d = root / "sim_v1" / "dev"
    (d / "noisy").mkdir(parents=True)
    t = np.arange(8000) / 8000
    rows = ["id,transcript,keywords,lang"]
    for i in range(n):
        sf.write(d / "noisy" / f"c{i}.wav", (0.5 * np.sin(2 * np.pi * 300 * t)).astype(np.float32), 8000)
        rows.append(f"c{i},moja mbili tatu,mbili,sw")
    (d / "transcripts.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return d


def test_live_wer_goes_through_the_service_and_stores_no_text(tmp_path, live):
    live()
    out = tmp_path / "out"
    assert W.main(["--data", str(dev_set(tmp_path)), "--out", str(out)]) == 0
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    g = s["groups"]["noisy:all"]
    assert s["counts"] == {"ok": 3, "fallback": 0, "skipped": 0, "error": 0}
    assert g["raw"]["wer"] == pytest.approx(1 / 3) and g["enhanced"]["wer"] == 0
    assert g["wer_rel_reduction_pct"] == pytest.approx(100)
    assert g["raw"]["keyword_rate"] == 0 and g["enhanced"]["keyword_rate"] == 1 and g["keyword_gain_pp"] == 100
    assert s["checks"]["wer_rel_reduction_ge_target"] and s["checks"]["no_fallbacks"]
    assert s["models_reported"] == ["deepfilter_runb"]
    for f in ("summary.json", "summary.md"):          # aggregates only
        assert "mbili" not in (out / f).read_text(encoding="utf-8")


def test_live_wer_fallback_invalidates_the_run(tmp_path, live):
    live(fallback=True)
    out = tmp_path / "out"
    assert W.main(["--data", str(dev_set(tmp_path, 2)), "--out", str(out)]) == 2
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["counts"]["fallback"] == 2 and s["checks"]["no_fallbacks"] is False


def test_live_wer_refuses_locked_data_and_unready_models(tmp_path, live):
    with pytest.raises(SystemExit, match="must not be used"):
        W.main(["--data", str(tmp_path / "qi_test"), "--out", str(tmp_path / "o")])
    live()
    with pytest.raises(RuntimeError, match="not ready"):
        W.main(["--data", str(dev_set(tmp_path)), "--model", "rnnoise", "--out", str(tmp_path / "o")])


def test_demo_machine_service_timing_and_report(tmp_path, live, monkeypatch):
    live()
    monkeypatch.setattr(D, "engine_timing", lambda model, samples, repeats: {
        "model": model, "status": "ok", "stream_call_ms": {"median_ms": 1.0, "p95_ms": 2.0, "p99_ms": 3.0, "max_ms": 4.0},
        "file_throughput_x": 6.0, "file_rtf": 0.17, "sustained_stream_throughput_x": 5.5, "fixed_delay_ms": 20.0,
        "latency_max_observed_ms": 24.0, "latency_p95_observed_ms": 22.0, "latency_target": "Achieved",
        "alignment_verified": True, "one_core_affinity": True})
    code = D.main(["--label", "test-laptop", "--models", "deepfilter_runb", "--repeats", "3", "--asr-repeats", "2",
                   "--out", str(tmp_path)])
    r = json.loads((tmp_path / "test-laptop" / "summary.json").read_text(encoding="utf-8"))
    m = r["machine"]
    assert m["cpu"] and m["logical_cpus"] >= 1 and "hostname" not in json.dumps(m).lower()
    s = r["service"]
    assert s["enhance_short"]["request_s"]["n"] == 2 and s["enhance_30s"]["clip_seconds"] == 30
    assert s["enhance_short"]["fallbacks"] == 0 and s["transcribe_both"]["warm_request_s"]["n"] == 1
    assert r["checks"]["deepfilter_runb_latency_below_30ms"] is True
    assert r["checks"]["service_no_fallbacks"] is True
    md = (tmp_path / "test-laptop" / "summary.md").read_text(encoding="utf-8")
    assert "Demo machine timing — test-laptop" in md and "Transcribe before & after" in md
    assert code in (0, 2)  # depends on this machine's background load


def test_demo_machine_checks_flag_battery_slow_engine_and_fallback():
    machine = {"power_plugged": False, "background_cpu_percent": 50}
    engines = [{"model": "m", "status": "ok", "latency_max_observed_ms": 41.0, "file_rtf": 0.5,
                "sustained_stream_throughput_x": 0.8}, {"model": "x", "status": "failed: missing"}]
    service = {"enhance_short": {"fallbacks": 1}, "enhance_30s": {"fallbacks": 0, "request_rtf_median": 1.2},
               "transcribe_both": {"first_request_s": 80, "warm_request_s": {}}}
    c = D.checks(machine, engines, service)
    assert c == {"on_mains_power": False, "background_cpu_below_25pct": False, "m_latency_below_30ms": False,
                 "m_file_rtf_le_0.2": False, "m_stream_keeps_up": False, "x_engine_ran": False,
                 "service_no_fallbacks": False, "service_30s_clip_faster_than_real_time": False,
                 "service_30s_clip_rtf_le_0.2": False, "transcribe_first_within_half_timeout": False}


def test_english_digits_score_as_words_but_swahili_is_untouched():
    assert W.score("zero one two", "0, 1, 2...", [], "en")["we"] == 0
    assert W.score("zero one twenty", "0 1 20", [], "en")["we"] == 1      # multi-digit not spelled
    assert W.score("moja mbili", "1 2", [], "sw")["we"] == 2
