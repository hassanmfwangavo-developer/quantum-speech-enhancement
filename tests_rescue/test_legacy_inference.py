"""Actual separately provisioned legacy DLL tests; no fake neural models or skipped cases."""
from pathlib import Path
import urllib.request,socket
import numpy as np
import pytest
from audio_pipeline import AudioPipeline,PipelineConfig,ModelUnavailable
from audio_pipeline.denoisers.rnnoise_legacy import LegacyRNNoiseDenoiser
from audio_pipeline.ingestion import read_wav,float_to_pcm
from audio_pipeline.streaming import StreamingSession
from evaluation.latency import measure_causal_latency

ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.neural
def test_actual_legacy_reset_and_separate_native_states():
    a=LegacyRNNoiseDenoiser();b=LegacyRNNoiseDenoiser()
    try:
        frames=np.random.default_rng(28).normal(0,.08,(20,480)).astype(np.float32)
        assert a.state!=b.state
        ya=np.stack([a.process_frame(f) for f in frames])
        yb=np.stack([b.process_frame(f) for f in frames])
        assert np.array_equal(ya,yb) and np.isfinite(ya).all()
        a.reset();assert np.array_equal(np.stack([a.process_frame(f) for f in frames]),ya)
        assert a.get_metadata()['algorithmic_delay_ms']==10
        assert a.get_metadata()['commercial_approval'] is False
    finally:a.close();b.close()


@pytest.mark.neural
def test_actual_legacy_telephone_partitions_duration_delay_and_flush():
    x=read_wav(ROOT/'samples/development_noisy.wav').samples;raw=float_to_pcm(x)
    cfg=PipelineConfig(model='rnnoise_legacy',fail_safe=False)
    output=[]
    for chunk in (20,40,80,160,617):
        with StreamingSession(cfg) as session:
            pieces=[session.process(raw[i:i+chunk*2]) for i in range(0,len(raw),chunk*2)];pieces.append(session.flush())
            assert session.flush()==b'';joined=b''.join(pieces);assert len(joined)==len(raw);output.append(joined)
            assert not session.get_metadata()['fallback'] and session.get_metadata()['alignment_removed_samples']==100
    assert all(value==output[0] for value in output)
    r=measure_causal_latency(x,cfg,10)
    assert r['alignment']['verified'] and r['alignment']['residual_lag_samples']==0
    assert r['first_live_output_event']['input_ready_ms']==20
    assert r['session']['model']['neural'] and r['session']['model']['name']=='rnnoise_legacy'
    assert r['session']['latency']['fixed_signal_delay_ms']==12.5


@pytest.mark.neural
def test_actual_legacy_offline_inference(monkeypatch):
    def denied(*args,**kwargs):raise AssertionError('No network during inference')
    monkeypatch.setattr(socket.socket,'connect',denied);monkeypatch.setattr(urllib.request,'urlopen',denied)
    x=read_wav(ROOT/'samples/0_jackson_10.wav').samples
    r=AudioPipeline(PipelineConfig(model='rnnoise_legacy',fail_safe=False)).process_array(x)
    assert len(r.audio)==len(x) and not r.metadata['fallback'] and r.metadata['model']['neural']


@pytest.mark.neural
@pytest.mark.mock
def test_legacy_runtime_failure_is_explicit_bounded_fallback():
    x=read_wav(ROOT/'samples/0_jackson_10.wav').samples;raw=float_to_pcm(x)
    with StreamingSession(PipelineConfig(model='rnnoise_legacy',max_chunk_samples=80)) as s:
        original=s.engine.process_frame;calls=0
        def injected(frame):
            nonlocal calls
            calls+=1
            if calls==4:raise ModelUnavailable('controlled failure after actual inference')
            return original(frame)
        s.engine.process_frame=injected
        pieces=[s.process(raw[i:i+160]) for i in range(0,len(raw),160)];pieces.append(s.flush())
        assert len(b''.join(pieces))==len(raw)
        meta=s.get_metadata();assert meta['fallback'] and meta['warning_history_samples']<=16 and s.engine.state is None
