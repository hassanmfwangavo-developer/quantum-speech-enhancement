import tracemalloc
import numpy as np
import pytest
from audio_pipeline import PipelineConfig
from audio_pipeline.streaming import StreamingSession
from audio_pipeline.denoisers.base import Denoiser
from audio_pipeline.denoisers.dsp_fallback import DSPFallback
from audio_pipeline.ingestion import float_to_pcm, pcm_to_float
from audio_pipeline.resampling import StreamingResampler
from evaluation.resampling_benchmark import ReferenceResampler


@pytest.mark.parametrize("source,target", [(8000,16000),(8000,48000),(16000,8000),(48000,8000),(16000,48000),(48000,16000)])
def test_polyphase_matches_independent_original_fir(source, target):
    x = np.random.default_rng(93).normal(0,.1,1177).astype(np.float32)
    reference, new = ReferenceResampler(source,target), StreamingResampler(source,target)
    old = np.concatenate([reference.process(v) for v in np.array_split(x,97)])
    out = np.concatenate([new.process(v) for v in np.array_split(x,97)])
    np.testing.assert_allclose(old,out,atol=2e-7,rtol=2e-6)
    assert new.state.dtype == np.float32 and len(new.state) <= 120
    # Full and arbitrarily partitioned streams have exactly identical sums.
    np.testing.assert_array_equal(StreamingResampler(source,target).process(x),out)


def test_causal_polyphase_antialiasing():
    t = np.arange(48000)/48000
    y = StreamingResampler(48000,8000).process(np.sin(2*np.pi*10000*t).astype(np.float32))
    assert np.sqrt(np.mean(y[200:-200]**2)) < .002


@pytest.mark.mock
def test_five_minute_session_uses_bounded_state_and_independent_model():
    class Cheap(Denoiser):
        sample_rate, frame_size = 8000, 800
        def __init__(self): self.calls=0
        def process_frame(self,x): self.calls+=1; return x.copy()
    cfg = PipelineConfig(model="passthrough", max_seconds=1, timing_history_size=31)
    session = StreamingSession(cfg, lambda _: Cheap())
    other = StreamingSession(cfg, lambda _: Cheap())
    identity = id(session.engine)
    chunk = float_to_pcm(np.sin(np.arange(8000)*.1).astype(np.float32)*.1)
    total = 0
    tracemalloc.start()
    try:
        for _ in range(300):
            total += len(session.process(chunk))//2
            assert id(session.engine)==identity and len(session.native)<800
            assert len(session.frame_timings)<=31 and len(session.warnings)<=16
        total += len(session.flush())//2
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert total==300*8000 and session.engine.calls>=3000
    assert peak < 2_000_000 and other.engine.calls==0
    session.reset(); assert session.received==0 and session.engine.calls==0
    session.close(); other.close()


@pytest.mark.mock
def test_fallback_gain_transition_preserves_order_without_repeating_speech():
    class Fails(Denoiser):
        sample_rate,frame_size = 8000,80
        def __init__(self):self.calls=0
        def process_frame(self,x):
            self.calls+=1
            if self.calls==4:raise RuntimeError("fixture failure")
            return x*.2
    session=StreamingSession(PipelineConfig(model="passthrough",highpass_hz=0,wet=1),lambda _:Fails())
    x=np.full(800,.2,np.float32)
    y=pcm_to_float(session.process(float_to_pcm(x))+session.flush())
    assert len(y)==len(x) and session.fallback and len(session.warnings)==1
    assert np.max(np.abs(np.diff(y[239:401])))<.002
    assert abs(float(y[-1])-.2)<1/32768
    assert session.get_metadata()["output_kind"].startswith("passthrough")


def test_dsp_reset_restores_fresh_state():
    engine=DSPFallback();frame=np.full(480,.2,np.float32)
    first=engine.process_frame(frame)
    for _ in range(50):engine.process_frame(frame)
    engine.reset()
    np.testing.assert_array_equal(first,engine.process_frame(frame))
