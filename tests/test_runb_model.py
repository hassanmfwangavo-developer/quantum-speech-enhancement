import numpy as np
import pytest
from fastapi.testclient import TestClient
from api.main import create_app
from audio_pipeline import PipelineConfig
from audio_pipeline.denoisers import create_denoiser, RUNB_DIR
from audio_pipeline.exceptions import ModelUnavailable
from audio_pipeline.ingestion import wav_bytes


class Result:
    def __init__(self, audio): self.audio = audio; self.metadata = {'model': {'name': 'fake'}}


def test_api_accepts_runb_and_passes_it_to_the_pipeline():
    seen = []
    def processor(cfg, x, control):
        seen.append((cfg.model, cfg.wet)); return Result(x)
    with TestClient(create_app(model_provider=lambda: [], processor=processor)) as client:
        r = client.post('/api/audio/enhance?model=deepfilter_runb&wet=1', files={'file': ('x.wav', wav_bytes(np.zeros(800, np.float32)))})
        assert r.status_code == 200, r.text
    assert seen == [('deepfilter_runb', 1.0)]


def test_missing_runb_bundle_is_unavailable_not_a_crash(tmp_path):
    with pytest.raises(ModelUnavailable):
        create_denoiser(PipelineConfig(model='deepfilter_runb', model_path=str(tmp_path / 'missing')))


@pytest.mark.skipif(not (RUNB_DIR / 'streaming-model.json').exists(), reason='Run B bundle not provisioned on this machine')
def test_runb_bundle_loads_with_zero_lookahead():
    model = create_denoiser(PipelineConfig(model='deepfilter_runb', fail_safe=False))
    try:
        meta = model.get_metadata()
        assert meta['name'] == 'deepfilter_runb' and meta['lookahead_frames'] == 0 and meta['attenuation_db'] == 10
        assert meta['source']['checkpoint_sha256'].startswith('e73b4e80')
        assert np.isfinite(model.process_frame(np.zeros(model.frame_size, np.float32))).all()
    finally:
        model.close()
