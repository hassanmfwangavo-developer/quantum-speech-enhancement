import numpy as np
import pytest
from audio_pipeline import PipelineConfig
from audio_pipeline.denoisers.base import Denoiser
from evaluation.latency import classify_latency, measure_causal_latency


@pytest.mark.parametrize("value,verified,result", [(29.9, True, "Achieved"), (30, True, "Not achieved"),
    (31, True, "Not achieved"), (20, False, "Pending verification"), (None, True, "Pending verification")])
def test_acceptance_uses_relevant_measured_result(value, verified, result):
    assert classify_latency(value, verified=verified) == result


@pytest.mark.parametrize("chunk_ms", [2.5, 5, 10, 20])
@pytest.mark.mock
def test_causal_timestamps_do_not_hide_buffering(chunk_ms):
    class KnownDelay(Denoiser):
        sample_rate = 8000
        frame_size = 80
        delay_samples = 160
        def __init__(self): self.history = np.zeros(160, np.float32)
        def process_frame(self, x):
            joined = np.concatenate((self.history, x))
            out, self.history = joined[:80].copy(), joined[80:].copy()
            return out
    x = np.random.default_rng(4).normal(0, .1, 1600).astype(np.float32)
    result = measure_causal_latency(x, PipelineConfig(model="passthrough", highpass_hz=0), chunk_ms, factory=lambda _: KnownDelay())
    assert result["output_samples"] == len(x) and result["alignment"]["verified"]
    events = result["events"]
    first = next(e for e in events if e["output_samples"])
    # Even after aligned output trimming, the original first sample is not
    # available until three frames, or two 20ms chunks, have actually arrived.
    assert first["input_ready_ms"] == (40 if chunk_ms == 20 else 30)
    assert result["latency_from_sample_capture"]["max_ms"] >= (39.875 if chunk_ms == 20 else 29.875)
    assert all(e["output_available_ms"] >= e["input_ready_ms"] for e in events)


@pytest.mark.neural
@pytest.mark.parametrize('chunk_ms',[2.5,5,10,20])
def test_actual_neural_causal_availability_keeps_real_buffering(chunk_ms):
    # Deterministic excitation verifies timing/alignment, never intelligibility.
    x=np.random.default_rng(51).normal(0,.1,1600).astype(np.float32)
    result=measure_causal_latency(x,PipelineConfig(model='rnnoise',fail_safe=False),chunk_ms)
    assert result['input_samples']==result['output_samples']==len(x)
    assert result['alignment']['verified'] and not result['session']['fallback']
    assert result['latency_target']=='Not achieved'
    assert result['latency_from_sample_capture']['max_ms']>=32.375
