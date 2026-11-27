import json,sys,types,hashlib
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
        def get_inputs(self):return [types.SimpleNamespace(name='audio',type='tensor(float)',shape=[1,160]),types.SimpleNamespace(name='state_in',type='tensor(float)',shape=[1,64])]
        def get_outputs(self):return [types.SimpleNamespace(name='enhanced',type='tensor(float)',shape=[1,160]),types.SimpleNamespace(name='state_out',type='tensor(float)',shape=[1,64])]
    monkeypatch.setitem(sys.modules,'onnxruntime',types.SimpleNamespace(SessionOptions=Options,InferenceSession=FakeRuntime))
    spec=json.load(open('models/custom.example.json'))
    model=tmp_path/'custom.onnx';model.write_bytes(b'explicitly fake ONNX contract fixture')
    spec['model_sha256']=hashlib.sha256(model.read_bytes()).hexdigest()
    path=tmp_path/'model.json';path.write_text(json.dumps(spec))
    engine=ONNXDenoiser(path)
    np.testing.assert_allclose(engine.process_frame(np.ones(160)),.5)
    assert np.all(engine.states['state_in']==1)
    engine.reset();assert not engine.states['state_in'].any()
