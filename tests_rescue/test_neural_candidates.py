"""Actual optional ONNX assets required. Run explicitly in the isolated rescue venv.

No skip clauses: missing assets/runtime fail instead of claiming inference passed.
"""
import hashlib,importlib.util
from pathlib import Path
import numpy as np
import pytest
from audio_pipeline import PipelineConfig,AudioError,ModelUnavailable
from audio_pipeline.ingestion import read_wav,float_to_pcm,pcm_to_float
from audio_pipeline.streaming import StreamingSession
from evaluation.neural_candidates import CallV4,DPDFNet8k,cpu_model,ASSETS
from evaluation.latency import measure_causal_latency

ROOT=Path(__file__).resolve().parents[1]
ASSET_DIR=ROOT/'work/latency-rescue/assets'


@pytest.mark.neural
@pytest.mark.parametrize('cls,filename',[(CallV4,'call_denoiser_v4.onnx'),(DPDFNet8k,'dpdfnet2_8khz.onnx')])
def test_actual_model_cpu_state_reset_and_native_output(cls,filename):
    engine=cls(ASSET_DIR/filename)
    try:
        frames=np.random.default_rng(10).normal(0,.05,(12,engine.frame_size)).astype(np.float32)
        first=np.stack([engine.process_frame(f) for f in frames])
        assert engine.neural and np.isfinite(first).all() and first.shape==frames.shape
        assert engine.runtime.get_providers()==['CPUExecutionProvider']
        assert engine.state.nbytes<200000
        engine.reset()
        second=np.stack([engine.process_frame(f) for f in frames])
        assert np.array_equal(first,second)
        with pytest.raises(AudioError):engine.process_frame(np.full(engine.frame_size,np.nan,np.float32))
    finally:engine.close()


@pytest.mark.neural
@pytest.mark.parametrize('cls,filename',[(CallV4,'call_denoiser_v4.onnx'),(DPDFNet8k,'dpdfnet2_8khz.onnx')])
def test_actual_pipeline_partition_duration_alignment_and_isolation(cls,filename):
    x=read_wav(ROOT/'samples/development_noisy.wav').samples;raw=float_to_pcm(x)
    factory=lambda _:cls(ASSET_DIR/filename)
    cfg=PipelineConfig(model='onnx',fail_safe=False)
    outputs=[]
    for chunk in (40,160,617):
        with StreamingSession(cfg,factory=factory) as session:
            parts=[session.process(raw[i:i+chunk*2]) for i in range(0,len(raw),chunk*2)]
            parts.append(session.flush());assert session.flush()==b''
            result=b''.join(parts);assert len(result)==len(raw);outputs.append(result)
            assert not session.get_metadata()['fallback']
    assert outputs[0]==outputs[1]==outputs[2]
    with StreamingSession(cfg,factory=factory) as a,StreamingSession(cfg,factory=factory) as b:
        a.process(raw[:1600])
        assert b.received==0 and b.frame_count==0
        a.reset();assert a.process(raw[:1600])==b.process(raw[:1600])
    result=measure_causal_latency(x,cfg,10,factory=factory)
    assert result['alignment']['verified'] and result['alignment']['residual_lag_samples']==0
    assert result['session']['model']['neural'] and not result['session']['fallback']


def test_asset_integrity_rejects_wrong_bytes_before_runtime(tmp_path):
    bad=tmp_path/'bad.onnx';bad.write_bytes(b'bad')
    with pytest.raises(ModelUnavailable):cpu_model(bad,'call_v4')
    bad.write_bytes(b'0'*ASSETS['call_v4']['bytes'])
    with pytest.raises(ModelUnavailable,match='SHA256'):cpu_model(bad,'call_v4')
