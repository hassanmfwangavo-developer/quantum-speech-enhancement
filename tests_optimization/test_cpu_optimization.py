"""Buffer/operation correctness and synthetic workflow tests, not quality evidence."""
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from torch import nn
from audio_pipeline import PipelineConfig,AudioError
from audio_pipeline.ingestion import write_wav
from audio_pipeline.denoisers.deepfilter_stream import DeepFilterStreamingDenoiser,GroupedFrameConv
from evaluation.streaming_validation import native_equivalence
from evaluation.streaming_development import development_manifest,evaluate_development,file_sha,reject_official_path

ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.mock
@pytest.mark.parametrize('cin,cout,kernel,groups,stride,dilation',[
    (64,64,(1,3),64,(1,1),(1,1)),(64,64,(5,1),64,(1,1),(1,1)),
    (2,64,(3,3),2,(1,1),(1,1)),(4,8,(3,3),2,(1,2),(1,2))])
def test_grouped_matrix_operation_matches_pytorch_convolution(cin,cout,kernel,groups,stride,dilation):
    torch.manual_seed(440)
    layer=nn.Conv2d(cin,cout,kernel,groups=groups,stride=stride,dilation=dilation,padding=(0,dilation[1]),bias=True).eval()
    x=torch.randn(1,cin,kernel[0],16)
    with torch.inference_mode():
        assert torch.allclose(GroupedFrameConv(layer)(x),layer(x),atol=2e-6,rtol=2e-5)


@pytest.mark.neural
def test_returned_audio_and_spectral_outputs_do_not_alias_reused_input_or_state():
    model=DeepFilterStreamingDenoiser();rng=np.random.default_rng(443)
    try:
        saved=[model.process_frame(rng.normal(0,.03,480).astype(np.float32)) for _ in range(8)]
        copies=[v.copy() for v in saved]
        for _ in range(16):model.process_frame(rng.normal(0,.03,480).astype(np.float32))
        assert all(np.array_equal(a,b) for a,b in zip(saved,copies))
        model.reset();results=[]
        for _ in range(8):
            spectrum=(rng.normal(0,.001,481)+1j*rng.normal(0,.001,481)).astype(np.complex64)
            erb,unit=model.features(spectrum);value=model.spectral_step(spectrum,erb,unit)
            if value is not None:results.append((value,value.copy()))
        assert all(np.array_equal(a,b) and not any(np.shares_memory(a,s) for s in model.history) for a,b in results)
        assert any(state.hidden is not None for _,state in model.states if hasattr(state,'hidden'))
        model.reset();assert model.state_summary()['frames']==0
    finally:model.close()


@pytest.mark.neural
@pytest.mark.parametrize('lookahead',[2,0])
def test_strict_native_oracle_for_current_and_future_compatible_configuration(lookahead):
    result=native_equivalence(ROOT/f'models/experiments/ft_v1_la{lookahead}')
    assert result['passed'] and result['waveform_max_absolute_error']<1e-7


def manifest(tmp_path):
    wave=tmp_path/'fixture.wav';write_wav(wave,np.zeros(800,np.float32))
    records=[{'id':str(i),'language':lang,'reference':reference,'clean_audio':'fixture.wav','noisy_audio':'fixture.wav',
        'clean_sha256':file_sha(wave),'noisy_sha256':file_sha(wave)} for i,(lang,reference) in enumerate([('sw','a b'),('en','c d')])]
    spec={'purpose':'development','dataset':'sim_v1/dev','official_quantum_audio':False,'approved_for_optimization':True,'transcripts_verified':True,
        'audio_root':str(tmp_path),'pipeline':asdict(PipelineConfig(model='deepfilter_ft_v1_streaming',max_chunk_samples=80,fail_safe=False)),
        'records':records,'model_identity':{},'asr':{}}
    path=tmp_path/'manifest.json';path.write_text(json.dumps(spec),encoding='utf-8');return path,spec


@pytest.mark.mock
def test_development_workflow_reports_language_counts_clean_safety_and_privacy(tmp_path):
    path,spec=manifest(tmp_path)
    class SyntheticASR:
        values=iter(['a b','a b','a x','a b','c d','c z','c x','c d'])
        def transcribe(self,samples,language):return next(self.values)
    result=evaluate_development(path,asr=SyntheticASR(),streamer=lambda x,cfg,identity:(x.copy(),.01,.02))
    combined=result['metrics']['combined']
    assert combined['noisy']['reference_words']==4 and combined['noisy']['relative_improvement_pct']==100
    assert combined['clean_safety_delta_pp']==25 and not combined['clean_safety_at_most_1pp']
    assert result['missing_languages']==['mixed'] and not result['model_accepted']
    assert result['asr_implementation']=='SyntheticASR'
    assert all(record['reference'] not in json.dumps(result) for record in spec['records']) and str(tmp_path) not in json.dumps(result)


@pytest.mark.mock
def test_official_declaration_rejected_before_any_audio_access(tmp_path,monkeypatch):
    path,spec=manifest(tmp_path);spec['official_quantum_audio']=True;path.write_text(json.dumps(spec),encoding='utf-8')
    def forbidden(*args):raise AssertionError('Audio must not be read')
    monkeypatch.setattr('evaluation.streaming_development.file_sha',forbidden)
    with pytest.raises(AudioError,match='development'):development_manifest(path)
    with pytest.raises(AudioError,match='Official'):reject_official_path(tmp_path/'official_evaluation'/'sim_v1'/'dev')
    with pytest.raises(AudioError,match='Official'):development_manifest(tmp_path/'official_evaluation'/'unopened.json')
    with pytest.raises(AudioError,match='JSON manifest'):development_manifest(tmp_path/'unopened.wav')


@pytest.mark.mock
def test_development_freeze_rejects_changed_audio(tmp_path):
    path,spec=manifest(tmp_path);(tmp_path/'fixture.wav').write_bytes(b'changed')
    with pytest.raises(AudioError,match='hash mismatch'):development_manifest(path)
