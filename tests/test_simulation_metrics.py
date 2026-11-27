import numpy as np
import pytest
from audio_pipeline.noise_simulation import *
from evaluation.audio_metrics import reference_metrics,comparison_data
from evaluation.wer import word_errors,paired_wer
from evaluation.key_details import detail_accuracy


@pytest.mark.parametrize('kind',['white','pink','wind','traffic','crowd'])
def test_noise_reproducible_snr(kind):
    x=np.sin(np.arange(8000)*.3)*.1;n=noise(kind,len(x),seed=3)
    np.testing.assert_array_equal(n,noise(kind,len(x),seed=3))
    ref,y,_=mix_at_snr(x,n,5)
    assert abs(reference_metrics(ref,y)['snr_db']-5)<.001
    assert max(abs(y))<=.981


@pytest.mark.parametrize('codec',['alaw','ulaw'])
def test_codec(codec):
    x=np.linspace(-.9,.9,8000,dtype=np.float32);y=codec_roundtrip(x,codec)
    assert y.shape==x.shape and np.max(abs(y-x))<.04


def test_packet_loss_and_lowpass():
    x=np.ones(8000,np.float32)
    assert not packet_loss(x,1).any()
    np.testing.assert_array_equal(packet_loss(x,.4),packet_loss(x,.4))
    assert abs(telephone_bandlimit(x)[-1])<.001


def test_wer_and_business_scoring():
    r=word_errors('Juma ana shilingi mia moja','Juma ana mia mbili')
    assert r['errors']==2 and r['reference_words']==5
    assert word_errors('a b','a x b')['insertions']==1
    assert word_errors('a b','a')['deletions']==1
    assert word_errors('a b','a c')['substitutions']==1
    assert paired_wer([{'reference':'moja mbili','raw_hypothesis':'moja tatu','enhanced_hypothesis':'moja mbili'}])['relative_wer_reduction_percent']==100
    assert detail_accuracy({'amount':'1000','location':'Dar es Salaam'},{'amount':'1000','location':'Arusha'})['accuracy']==.5


def test_bounded_frontend_data():
    p=comparison_data(np.zeros(8000,np.float32))
    assert len(p['waveform']['min'])<=400
    assert len(p['spectrogram']['power_db'])<=64
    assert len(p['spectrogram']['times_seconds'])<=120
