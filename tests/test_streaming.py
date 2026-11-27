from dataclasses import replace
import numpy as np
import pytest
from audio_pipeline import *
from audio_pipeline.streaming import StreamingSession
from audio_pipeline.denoisers.base import Denoiser
from audio_pipeline.ingestion import float_to_pcm,pcm_to_float,read_wav


def stream(x,sizes,config=None,factory=None):
    s=StreamingSession(config or PipelineConfig(model='passthrough',highpass_hz=0),factory)
    raw=float_to_pcm(x); out=[];pos=0
    for size in sizes:
        out.append(s.process(raw[pos:pos+size*2]));pos+=size*2
        assert len(s.native)<s.engine.frame_size
    if pos<len(raw): out.append(s.process(raw[pos:]))
    out.append(s.flush());return b''.join(out),s


@pytest.mark.parametrize('n',[1,7,79,80,81,177,803,8000])
def test_partial_frames_and_duration(n):
    x=(.2*np.sin(np.arange(n)*.15)).astype(np.float32)
    a,s=stream(x,[n]);b,_=stream(x,[1]*n)
    assert len(a)==n*2 and a==b and s.flush()==b''


def test_resampler_alignment_and_tail():
    x=np.zeros(1000,np.float32);x[300]=.5
    y,_=stream(x,[63,100,99]);y=pcm_to_float(y)
    assert np.argmax(abs(y))==300
    assert max(abs(y[500:]))<1e-4


def test_reset_and_isolation_and_limits():
    cfg=PipelineConfig(model='passthrough',max_seconds=1,stream_max_seconds=1)
    x=np.sin(np.arange(800)*.15).astype(np.float32)*.1;raw=float_to_pcm(x)
    a=AudioPipeline(cfg).create_session();b=AudioPipeline(cfg).create_session()
    first=a.process(raw)+a.flush()
    b.process(bytes(len(raw)));b.flush()
    a.reset();assert a.process(raw)+a.flush()==first
    with pytest.raises(SessionClosed):a.process(raw)
    a.reset()
    with pytest.raises(AudioError): a.process(b'bad')
    with pytest.raises(AudioError): a.process(bytes(16002))
    a.process(bytes(16000))
    with pytest.raises(AudioError): a.process(bytes(2))
    a.close();b.close()


@pytest.mark.mock
def test_runtime_fallback_and_delay_aligned_mix():
    class Delayed(Denoiser):
        delay_samples=480
        def __init__(self): self.history=np.zeros(480,np.float32)
        def process_frame(self,x):
            old=self.history;self.history=x.copy();return old
    x=np.sin(np.arange(803)*.2).astype(np.float32)*.2
    a,_=stream(x,[80]*10,PipelineConfig(model='passthrough',wet=1,highpass_hz=0),lambda _:Delayed())
    b,_=stream(x,[80]*10,PipelineConfig(model='passthrough',wet=.3,highpass_hz=0),lambda _:Delayed())
    assert a==b
    class Broken(Delayed):
        def process_frame(self,x): return np.full(480,np.nan,np.float32)
    c,s=stream(x,[80]*10,PipelineConfig(model='passthrough',highpass_hz=0),lambda _:Broken())
    assert s.fallback and s.warnings and len(c)==len(a)
    assert c==a


@pytest.mark.mock
def test_unavailable_is_explicit():
    def broken(_):raise ModelUnavailable('test unavailable')
    s=StreamingSession(PipelineConfig(),broken)
    assert s.fallback and s.get_metadata()['model']['name']=='passthrough'
    s.close()
    with pytest.raises(ModelUnavailable): StreamingSession(PipelineConfig(fail_safe=False),broken)


@pytest.mark.neural
def test_real_rnnoise_and_offline(monkeypatch,tmp_path):
    import socket
    def denied(*a,**k): raise AssertionError('network prohibited during inference')
    monkeypatch.setattr(socket,'create_connection',denied);monkeypatch.setattr(socket.socket,'connect',denied)
    from audio_pipeline.denoisers.rnnoise import RNNoiseDenoiser
    engine=RNNoiseDenoiser();x=np.random.default_rng(2).normal(0,.1,480).astype(np.float32)
    outputs=[engine.process_frame(x) for _ in range(8)];engine.reset()
    assert np.isfinite(outputs).all() and not np.allclose(outputs[-1],x)
    engine.close()
    speech=read_wav('samples/0_jackson_10.wav').samples
    cfg=PipelineConfig(model='rnnoise',fail_safe=False)
    result=AudioPipeline(cfg).process_array(speech)
    assert result.metadata['model']['neural'] and not result.metadata['fallback']
    assert len(result.audio)==len(speech)
    raw=float_to_pcm(speech)
    a=AudioPipeline(cfg).create_session();b=AudioPipeline(cfg).create_session()
    ya=a.process(raw[:320]);b.process(bytes(320));ya+=a.process(raw[320:])+a.flush()
    b.close()
    assert ya==float_to_pcm(result.audio)
    path=tmp_path/'out.wav';from audio_pipeline.ingestion import write_wav
    write_wav(path,result.audio);meta=read_wav(path).metadata
    assert (meta['sample_rate'],meta['channels'],meta['bit_depth'])==(8000,1,16)


@pytest.mark.neural
def test_actual_deepfilter():
    x=read_wav('samples/1_jackson_10.wav').samples
    result=AudioPipeline(PipelineConfig(model='deepfilter',fail_safe=False)).process_array(x)
    assert len(result.audio)==len(x) and not result.metadata['fallback']
    assert result.metadata['model']['neural'] and np.isfinite(result.audio).all()


@pytest.mark.performance
def test_short_benchmark():
    from evaluation.benchmark import benchmark
    report=benchmark(np.zeros(800,np.float32),model='passthrough',repeats=1)
    assert report['real_time_factor']>0
    assert report['stream_call']['p99_ms']>=report['stream_call']['median_ms']
