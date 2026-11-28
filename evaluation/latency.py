"""Causal output-availability measurement, separate from waveform alignment.

Controlled arrivals are derived from sample capture timestamps, not from when a
fast offline loop happens to run. Measured service time is serialized onto that
timeline. Optional real-time mode also includes observed scheduling lateness.
"""
from dataclasses import replace
from time import perf_counter_ns, sleep
import gc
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
    events, outputs, arrivals = [], [], []
    emitted = virtual_finish = 0
    gc_events = []; gc_started = {}
    origin = perf_counter_ns()

    def observe_gc(phase, info):
        generation = info['generation']; now = perf_counter_ns()
        if phase == 'start': gc_started[generation] = now
        elif generation in gc_started and len(gc_events) < 100:
            began = gc_started.pop(generation)
            gc_events.append({'generation': generation, 'start_relative_ns': began-origin, 'duration_ns': now-began})

    def totals(session):
        return (getattr(session, 'inference_seconds', 0.), getattr(session, 'resampling_seconds', 0.))

    def record(session, output, end, began, returned, before, *, flush=False, sleep_requested=0, sleep_return=None, backlog=0, harness=0):
        nonlocal emitted, virtual_finish
        duration = returned-began; ready = end*125_000
        available = returned-origin if realtime else max(ready, virtual_finish)+duration
        actual_arrival = began-origin if realtime else max(ready, virtual_finish)
        virtual_finish = available
        after = totals(session)
        inference = max(0., (after[0]-before[0])*1000)
        resampling = max(0., (after[1]-before[1])*1000)
        count = len(output)//2
        events.append({'input_ready_ms': ready/1e6, 'output_available_ms': available/1e6,
                       'processing_ms': duration/1e6, 'source_output_start_sample': emitted,
                       'output_samples': count, 'flush': flush,
                       'intended_arrival_relative_ns': ready, 'actual_arrival_relative_ns': actual_arrival,
                       'return_relative_ns': available, 'processing_duration_ns': duration,
                       'scheduler_lateness_ms': max(0, actual_arrival-ready)/1e6,
                       'sleep_requested_ms': sleep_requested/1e6,
                       'sleep_deadline_overshoot_ms': max(0, sleep_return-(origin+ready))/1e6 if sleep_requested and sleep_return is not None else 0.,
                       'previous_return_backlog_ms': backlog/1e6, 'harness_between_calls_ms': harness/1e6,
                       'adapter_service_ms': inference, 'resampling_ms': resampling,
                       'other_processing_ms': max(0., duration/1e6-inference-resampling),
                       'buffered_native_samples_after': len(getattr(session, 'native', ()))})
        if not flush: arrivals.append(actual_arrival)
        outputs.append(output); emitted += count

    initialization_started = perf_counter_ns()
    gc.callbacks.append(observe_gc)
    try:
        with (session_factory(cfg) if session_factory else StreamingSession(cfg, factory=factory)) as session:
            initialization_ms = (perf_counter_ns()-initialization_started)/1e6
            gc_events.clear(); gc_started.clear()
            origin = previous_return = perf_counter_ns()
            for start in range(0, len(samples), chunk_samples):
                if control: control.check()
                end = min(start+chunk_samples, len(samples)); deadline = origin+end*125_000
                before_wait = perf_counter_ns(); requested = max(0, deadline-before_wait) if realtime else 0
                backlog = max(0, previous_return-deadline) if realtime else 0
                harness = before_wait-previous_return
                if realtime:
                    # Absolute deadlines were already used in Phase2. Keep them; never accumulate relative sleeps.
                    # No spin or global timer changes. Early wakeups sleep again until the same deadline.
                    while (remaining := deadline-perf_counter_ns()) > 0:
                        sleep(remaining/1e9)
                wake = perf_counter_ns(); before = totals(session)
                began = perf_counter_ns(); out = session.process(raw[start*2:end*2]); returned = perf_counter_ns()
                record(session, out, end, began, returned, before, sleep_requested=requested, sleep_return=wake, backlog=backlog, harness=harness)
                previous_return = returned
            if control: control.check()
            before = totals(session); began = perf_counter_ns(); out = session.flush(); returned = perf_counter_ns()
            record(session, out, len(samples), began, returned, before, flush=True)
            metadata = session.get_metadata()
    finally:
        gc.callbacks.remove(observe_gc)
    # Compute sample-level statistics after the timed stream, rather than allocate lists/arrays
    # between paced callbacks. All return timestamps above remain the actual observed values.
    live_capture, live_chunk, actual_chunk, all_capture = [], [], [], []
    arrival_times = np.asarray(arrivals)/1e6
    for event in events:
        indices = np.arange(event['source_output_start_sample'], event['source_output_start_sample']+event['output_samples'])
        capture = (indices+1)/8
        source_chunk = np.minimum(np.ceil((indices+1)/chunk_samples)*chunk_samples, len(samples))/8
        delays = event['output_available_ms']-capture
        all_capture.extend(delays.tolist())
        if not event['flush']:
            live_capture.extend(delays.tolist())
            live_chunk.extend((event['output_available_ms']-source_chunk).tolist())
            chunk_indices = indices//chunk_samples
            actual_chunk.extend((event['output_available_ms']-arrival_times[chunk_indices]).tolist())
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
            "latency_from_actual_source_chunk_arrival": distribution(actual_chunk),
            "latency_including_eos": distribution(all_capture),
            "processing": distribution([e["processing_ms"] for e in events if not e["flush"]]),
            "scheduler_lateness": distribution([e['scheduler_lateness_ms'] for e in events if not e['flush']]),
            "sleep_deadline_overshoot": distribution([e['sleep_deadline_overshoot_ms'] for e in events if not e['flush']]),
            "previous_return_backlog": distribution([e['previous_return_backlog_ms'] for e in events if not e['flush']]),
            "harness_between_calls": distribution([e['harness_between_calls_ms'] for e in events if not e['flush']]),
            "gc_pauses": gc_events,
            "first_live_output_event": next((e for e in events if e['output_samples'] and not e['flush']), None),
            "measurement_version": "2: perf_counter_ns, absolute deadlines, raw events before post-run statistics",
            "alignment": alignment, "events": events, "session": metadata,
            "latency_target": classify_latency(maximum, verified=verified),
            "criterion": "Maximum observed live output availability minus source sample capture completion <30 ms",
            "verification_scope": "This finite fixture/run only; no hard worst-case, device, network or production scheduling guarantee",
            "timestamps": "Sample i capture completes at (i+1)/8000 s; chunk readiness at its last sample; output becomes available at process() return. EOS reported separately."}
