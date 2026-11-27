import hashlib
import zipfile
import numpy as np
import pytest
from audio_pipeline.native_assets import extract_verified
from audio_pipeline.exceptions import ModelUnavailable
from audio_pipeline.denoisers.rnnoise import RNNoiseDenoiser


def test_provider_extract_checks_hash_and_extracts_only_exact_member(tmp_path):
    wheel=tmp_path/'provider.whl'
    with zipfile.ZipFile(wheel,'w') as archive:
        archive.writestr('pyrnnoise/rnnoise.dll',b'non-neural test fixture')
        archive.writestr('../escape',b'must never extract')
    target=tmp_path/'native'
    with pytest.raises(ModelUnavailable):extract_verified(wheel,'0'*64,'pyrnnoise/rnnoise.dll',target)
    extract_verified(wheel,hashlib.sha256(wheel.read_bytes()).hexdigest(),'pyrnnoise/rnnoise.dll',target)
    assert target.read_bytes()==b'non-neural test fixture'
    assert not (tmp_path.parent/'escape').exists()


@pytest.mark.neural
def test_standalone_native_buffers_are_independent_and_outputs_are_owned():
    engine=RNNoiseDenoiser()
    try:
        assert engine.asset_verified
        first=engine.process_frame(np.ones(480,np.float32)*.1)
        snapshot=first.copy()
        engine.process_frame(np.zeros(480,np.float32))
        np.testing.assert_array_equal(first,snapshot)
        assert engine._input.shape==(480,) and engine._output.shape==(480,)
    finally:engine.close()
