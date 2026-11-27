"""Causal output-availability measurement, separate from waveform alignment.

Controlled arrivals are derived from sample capture timestamps, not from when a
fast offline loop happens to run. Measured service time is serialized onto that
timeline. Optional real-time mode also includes observed scheduling lateness.
"""
from dataclasses import replace
from time import perf_counter, sleep
import numpy as np
from scipy.signal import correlate, correlation_lags
from audio_pipeline import PipelineConfig
from audio_pipeline.streaming import StreamingSession
from audio_pipeline.ingestion import float_to_pcm, pcm_to_float


def distribution(values):
    x = np.asarray(values, dtype=float)
    if not len(x):
        return None
    return {"min_ms": float(x.min()), "mean_ms": float(x.mean()),
            "p50_ms": float(np.percentile(x, 50)), "p95_ms": float(np.percentile(x, 95)),
            "p99_ms": float(np.percentile(x, 99)), "max_ms": float(x.max())}


def classify_latency(value_ms, *, verified, threshold_ms=30.0):
    """A finite measured run is never a hard worst-case guarantee."""
    if not verified or value_ms is None or not np.isfinite(value_ms):
        return "Pending verification"
    return "Achieved" if value_ms < threshold_ms else "Not achieved"


def alignment_check(source, output):
    x, y = np.asarray(source, float), np.asarray(output, float)
    if len(x) != len(y) or not len(x) or x @ x < 1e-12 or y @ y < 1e-12:
        return {"residual_lag_samples": None, "verified": False, "reason": "No usable excitation/correlation"}
    correlation = correlate(y, x, method="fft")
    lag = int(correlation_lags(len(y), len(x))[np.argmax(np.abs(correlation))])
    score = float(np.max(np.abs(correlation)) / np.sqrt((x @ x) * (y @ y)))
    return {"residual_lag_samples": lag, "normalized_peak": score,
            "verified": abs(lag) <= 2 and score >= .2,
            "method": "Whole-clip correlation after existing fixed-delay alignment; no extra shift applied"}


def measure_causal_latency(samples, config=None, chunk_ms=10.0, *, realtime=False, factory=None, session_factory=None, control=None):
    if chunk_ms not in (2.5, 5.0, 10.0, 20.0) or not 0 < len(samples) <= 40000:
        raise ValueError("Causal measurement supports 2.5/5/10/20 ms chunks and <=5 seconds")
    cfg = config or PipelineConfig(model="rnnoise", fail_safe=False)
    chunk_samples = round(chunk_ms * 8)
    cfg = replace(cfg, max_chunk_samples=max(cfg.max_chunk_samples, chunk_samples))
    raw = float_to_pcm(samples)
    events, outputs, live_capture, live_chunk = [], [], [], []
    all_capture = []
    finish_ms = 0.0
    emitted = 0
    origin = perf_counter()

    def record(output, ready_ms, elapsed_ms, flush=False):
        nonlocal finish_ms, emitted
        if realtime:
            finish_ms = (perf_counter() - origin) * 1000
        else:
            finish_ms = max(ready_ms, finish_ms) + elapsed_ms
        count = len(output) // 2
        first = emitted
        indices = np.arange(first, first + count)
        capture_ms = (indices + 1) / 8
        # Original source chunk becoming available, distinct from capture time.
        source_chunk_ms = np.minimum(np.ceil((indices + 1) / chunk_samples) * chunk_samples, len(samples)) / 8
        capture_delays = finish_ms - capture_ms
        all_capture.extend(capture_delays.tolist())
        if not flush:
            live_capture.extend(capture_delays.tolist())
            live_chunk.extend((finish_ms - source_chunk_ms).tolist())
        events.append({"input_ready_ms": ready_ms, "output_available_ms": finish_ms,
                       "processing_ms": elapsed_ms, "source_output_start_sample": first,
                       "output_samples": count, "flush": flush})
        outputs.append(output)
        emitted += count

    initialization_started=perf_counter()
    with (session_factory(cfg) if session_factory else StreamingSession(cfg, factory=factory)) as session:
        initialization_ms=(perf_counter()-initialization_started)*1000
        origin=perf_counter()
        for start in range(0, len(samples), chunk_samples):
            if control:control.check()
            end = min(start + chunk_samples, len(samples))
            ready_ms = end / 8
            if realtime:
                wait = origin + ready_ms / 1000 - perf_counter()
                if wait > 0:
                    sleep(wait)
            begin = perf_counter()
            out = session.process(raw[start * 2:end * 2])
            record(out, ready_ms, (perf_counter() - begin) * 1000)
        begin = perf_counter()
        if control:control.check()
        out = session.flush()
        record(out, len(samples) / 8, (perf_counter() - begin) * 1000, flush=True)
        metadata = session.get_metadata()
    output = pcm_to_float(b"".join(outputs))
    alignment = alignment_check(pcm_to_float(raw), output)
    capture = distribution(live_capture)
    maximum = capture["max_ms"] if capture else None
    verified = alignment["verified"] and not metadata["fallback"]
    return {"chunk_ms": chunk_ms, "input_samples": len(samples), "output_samples": emitted,
            "session_initialization_ms":initialization_ms,
            "clock": "real wall clock with scheduled arrivals" if realtime else "controlled arrivals + measured serialized service time",
            "latency_from_sample_capture": capture,
            "latency_from_source_chunk_ready": distribution(live_chunk),
            "latency_including_eos": distribution(all_capture),
            "processing": distribution([e["processing_ms"] for e in events if not e["flush"]]),
            "alignment": alignment, "events": events, "session": metadata,
            "latency_target": classify_latency(maximum, verified=verified),
            "criterion": "Maximum observed live output availability minus source sample capture completion <30 ms",
            "verification_scope": "This finite fixture/run only; no hard worst-case, device, network or production scheduling guarantee",
            "timestamps": "Sample i capture completes at (i+1)/8000 s; chunk readiness at its last sample; output becomes available at process() return. EOS reported separately."}
