import hashlib,json
import pytest
from audio_pipeline.denoisers.onnx_contract import load_manifest
from audio_pipeline.exceptions import AudioError,ModelUnavailable


@pytest.mark.parametrize('mutation',[
    {'input_shape':[True,160]}, {'input_shape':[-1,-160]}, {'frame_size':160.0},
    {'sample_rate':44100}, {'model_type':'spectral'}, {'model_sha256':'bad'},
    {'states':[{'input_name':'audio','output_name':'state_out','shape':[1,64]}]},
    {'states':[{'input_name':'s','output_name':'t','shape':[1,1000001]}]},
    {'model_path':'../outside.onnx'}, {'version':''},
])
def test_reject_invalid_supplier_contract(tmp_path,mutation):
    spec=json.load(open('models/custom.example.json'))
    model=tmp_path/'custom.onnx';model.write_bytes(b'mock model bytes')
    spec['model_sha256']=hashlib.sha256(model.read_bytes()).hexdigest();spec.update(mutation)
    path=tmp_path/'manifest.json';path.write_text(json.dumps(spec))
    with pytest.raises((AudioError,ModelUnavailable)):load_manifest(path)


def test_supplier_hash_prevents_loading_modified_artifact(tmp_path):
    spec=json.load(open('models/custom.example.json'))
    (tmp_path/'custom.onnx').write_bytes(b'changed')
    path=tmp_path/'manifest.json';path.write_text(json.dumps(spec))
    with pytest.raises(ModelUnavailable,match='checksum'):load_manifest(path)
