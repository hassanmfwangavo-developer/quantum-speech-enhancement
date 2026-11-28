"""Timestamp oracle tests; these are explicitly not neural inference evidence."""
import gc
import numpy as np
import pytest
from audio_pipeline import PipelineConfig
from audio_pipeline.denoisers.dsp_fallback import Passthrough
from evaluation import latency


@pytest.mark.mock
def test_paced_oracle_keeps_late_arrivals_in_primary_latency(monkeypatch):
    class Clock:
        now=0
        def read(self):
            self.now+=1000
            return self.now
        def wait(self,seconds):
            self.now+=round(seconds*1e9)+25_000_000
    clock=Clock()
    monkeypatch.setattr(latency,'perf_counter_ns',clock.read)
    monkeypatch.setattr(latency,'sleep',clock.wait)
    class NativeIdentity(Passthrough):
        sample_rate=8000
        frame_size=80
    x=np.random.default_rng(551).normal(0,.1,800).astype(np.float32)
    r=latency.measure_causal_latency(x,PipelineConfig(model='passthrough',highpass_hz=0,wet=1),10,realtime=True,factory=lambda _:NativeIdentity())
    assert r['latency_from_sample_capture']['max_ms']>30
    assert r['latency_target']=='Not achieved'
    assert r['scheduler_lateness']['max_ms']>=25
    assert r['previous_return_backlog']['max_ms']>0
    assert r['latency_from_actual_source_chunk_arrival']['max_ms']<1
    assert all(e['return_relative_ns']>=e['actual_arrival_relative_ns']>=e['intended_arrival_relative_ns'] for e in r['events'] if not e['flush'])


@pytest.mark.mock
def test_absolute_deadlines_and_ns_event_accounting():
    x=np.random.default_rng(17).normal(0,.1,803).astype(np.float32)
    r=latency.measure_causal_latency(x,PipelineConfig(model='passthrough',highpass_hz=0,wet=1),5,factory=lambda _:Passthrough())
    events=[e for e in r['events'] if not e['flush']]
    assert [e['intended_arrival_relative_ns'] for e in events]==[min(i+40,len(x))*125000 for i in range(0,len(x),40)]
    assert r['output_samples']==len(x) and r['alignment']['verified']
    assert sum(e['output_samples'] for e in r['events'])==len(x)
    assert all(e['processing_duration_ns']>=0 and abs(e['processing_ms']-e['processing_duration_ns']/1e6)<1e-12 for e in r['events'])
    assert r['first_live_output_event']['source_output_start_sample']==0


def test_gc_observer_removed_on_initialization_failure():
    before=list(gc.callbacks)
    def broken(_):raise RuntimeError('oracle initialization failure')
    with pytest.raises(RuntimeError,match='oracle initialization'):
        latency.measure_causal_latency(np.ones(80,np.float32)*.1,factory=broken)
    assert gc.callbacks==before


def test_call_asymmetric_window_identity_ola():
    # DSP reconstruction only. No fake model is counted as an actual neural result.
    from evaluation.neural_candidates import call_windows
    analysis,synthesis=call_windows()
    product=analysis[352:]*synthesis
    assert np.allclose(product[:80]+product[80:],1,atol=2e-7)
    assert np.isfinite(analysis).all() and np.isfinite(synthesis).all()
    assert np.count_nonzero(analysis[:21])==0


def test_legacy_configuration_and_artifact_rejection(tmp_path):
    from audio_pipeline import ModelUnavailable
    from audio_pipeline.denoisers.rnnoise_legacy import LegacyRNNoiseDenoiser,NATIVE_BYTES
    assert PipelineConfig(model='rnnoise_legacy').model=='rnnoise_legacy'
    bad=tmp_path/'wrong.dll';bad.write_bytes(b'0'*NATIVE_BYTES)
    with pytest.raises(ModelUnavailable):LegacyRNNoiseDenoiser(bad)
