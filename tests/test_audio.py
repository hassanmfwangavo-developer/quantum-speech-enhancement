from dataclasses import replace
import numpy as np
import pytest
from scipy.signal import lfilter
from audio_pipeline.config import PipelineConfig
from audio_pipeline.exceptions import AudioError
from audio_pipeline.ingestion import *
from audio_pipeline.resampling import *


def test_pcm_roundtrip_extremes():
    x=np.array([-32768,-1,0,1,32767],np.int16)
    assert float_to_pcm(pcm_to_float(x.tobytes()))==x.tobytes()
    with pytest.raises(AudioError): pcm_to_float(b'x')


def test_wav_roundtrip_and_corruption(tmp_path):
    p=tmp_path/'x.wav'; x=np.sin(np.arange(800)*.2).astype(np.float32)*.3
    write_wav(p,x); a=read_wav(p)
    assert a.metadata['bit_depth']==16 and a.sample_rate==8000
    np.testing.assert_allclose(a.samples,x,atol=1/32768)
    with pytest.raises(AudioError): read_wav(wav_bytes(x)[:-2])
    with pytest.raises(AudioError): read_wav(b'bad wav')
    with pytest.raises(AudioError): read_wav(tmp_path/'missing.wav')


@pytest.mark.parametrize('x',[np.array([]),np.array([np.nan]),np.array([np.inf]),np.array([1.1]),np.zeros((5,3)),np.ones(4,dtype=np.int32)])
def test_reject_invalid(x):
    with pytest.raises(AudioError): validate_array(x)


def test_conversion_warnings_and_limits():
    assert 'Silence' in validate_array(np.zeros(8)).warnings[0]
    assert validate_array(np.array([32767],np.int16)).warnings
    with pytest.raises(AudioError): validate_array(np.zeros((10,2)),16000)
    assert len(validate_array(np.zeros((10,2)),16000,PipelineConfig(strict=False)).samples)==10
    with pytest.raises(AudioError): validate_array(np.zeros(8001),config=PipelineConfig(max_seconds=1))
    with pytest.raises(AudioError): validate_array(np.zeros(8),44100)


@pytest.mark.parametrize('a,b',[(8000,16000),(8000,48000),(16000,8000),(48000,8000)])
def test_resampling_duration_and_chunk_invariance(a,b):
    x=np.random.default_rng(7).normal(0,.1,1003).astype(np.float32)
    assert abs(len(resample(x,a,b))/b-len(x)/a)<=1/b
    whole=StreamingResampler(a,b); y=whole.process(x)
    chunked=StreamingResampler(a,b)
    z=np.concatenate([chunked.process(v) for v in np.array_split(x,37)])
    np.testing.assert_allclose(y,z,atol=1e-7)
    assert len(chunked.state)<=120


def test_alias_rejection():
    sr=48000; t=np.arange(sr)/sr
    y=resample(np.sin(2*np.pi*10000*t),sr,8000)
    assert np.sqrt(np.mean(y[100:-100]**2))<.002


@pytest.mark.parametrize('kwargs',[{'wet':2},{'gain_db':float('nan')},{'max_chunk_samples':8001},{'model':'missing'}])
def test_config(kwargs):
    with pytest.raises(AudioError): PipelineConfig(**kwargs)
