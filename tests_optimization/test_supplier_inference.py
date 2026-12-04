"""Run explicitly in the approved CPU model environment; no skipped fake inference."""
from pathlib import Path
import pickle
import numpy as np
import pytest
import torch
from audio_pipeline import AudioPipeline,PipelineConfig,ModelUnavailable
from audio_pipeline.ingestion import read_wav
from evaluation.supplier_model import SupplierFileModel,safe_state_dict,sha,CONFIG_SHA256,CHECKPOINT_SHA256

ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.mock
def test_safe_loader_rejects_executable_pickle(tmp_path):
    marker=tmp_path/'must-not-exist'
    class Executable:
        def __reduce__(self):return (eval,(f"__import__('pathlib').Path({str(marker)!r}).write_text('unsafe')",))
    path=tmp_path/'unsafe.pt';torch.save(Executable(),path)
    with pytest.raises(pickle.UnpicklingError):safe_state_dict(path)
    assert not marker.exists()


@pytest.mark.neural
def test_actual_original_tensor_identity_and_cpu():
    state=safe_state_dict(ROOT/'models/ft_v1/checkpoints/model_126.ckpt.best')
    assert len(state)>100 and all(v.device.type=='cpu' for v in state.values())
    assert torch.version.cuda is None
    assert sha(ROOT/'models/ft_v1/config.ini')==CONFIG_SHA256
    assert sha(ROOT/'models/ft_v1/checkpoints/model_126.ckpt.best')==CHECKPOINT_SHA256


@pytest.mark.neural
@pytest.mark.parametrize('lookahead',[2,1,0])
def test_actual_variant_exact_duration_attenuation_controls_and_repeatability(lookahead):
    model=SupplierFileModel(ROOT/f'models/experiments/ft_v1_la{lookahead}')
    x=read_wav(ROOT/'samples/development_noisy.wav').samples
    a=model.enhance(x,10);b=model.enhance(x,10)
    assert np.array_equal(a,b) and len(a)==len(x) and np.isfinite(a).all()
    assert np.allclose(model.enhance(x,None),model.enhance(x,0),atol=1e-6)
    assert not np.allclose(a,x,atol=1e-5)
    assert model.metadata()['streaming'] is False and model.metadata()['causal_latency_ms'] is None
    assert model.metadata()['checkpoint_sha256']==CHECKPOINT_SHA256 and model.info['lookahead_frames']==lookahead


def test_no_streaming_claim_for_file_profile():
    with pytest.raises(ModelUnavailable,match='file-only'):
        AudioPipeline(PipelineConfig(model='deepfilter_ft_v1_experimental')).create_session()


@pytest.mark.mock
def test_feature_loss_propagates_audio_gradient_without_training_encoder():
    from evaluation.wer_selection import frozen_feature_loss
    # Tiny linear oracle verifies autograd plumbing only, not actual multilingual ASR.
    encoder=torch.nn.Linear(4,2);audio=torch.ones(1,4,requires_grad=True)
    loss=frozen_feature_loss(encoder,audio,torch.zeros(1,4));loss.backward()
    assert audio.grad is not None and torch.isfinite(audio.grad).all()
    assert all(p.grad is None and not p.requires_grad for p in encoder.parameters())
