import json,sys,types
import numpy as np
import pytest
from audio_pipeline.denoisers.onnx_engine import ONNXDenoiser


@pytest.mark.mock
def test_onnx_waveform_and_state_contract(tmp_path,monkeypatch):
    class Options:pass
    class FakeRuntime:
        def __init__(self,path,sess_options,providers):
            assert providers==['CPUExecutionProvider']
            assert sess_options.intra_op_num_threads==sess_options.inter_op_num_threads==1
        def run(self,names,feeds):return [feeds['audio']*.5,feeds['state_in']+1]
    monkeypatch.setitem(sys.modules,'onnxruntime',types.SimpleNamespace(SessionOptions=Options,InferenceSession=FakeRuntime))
    spec=json.load(open('models/custom.example.json'))
    path=tmp_path/'model.json';path.write_text(json.dumps(spec))
    engine=ONNXDenoiser(path)
    np.testing.assert_allclose(engine.process_frame(np.ones(160)),.5)
    assert np.all(engine.states['state_in']==1)
    engine.reset();assert not engine.states['state_in'].any()
