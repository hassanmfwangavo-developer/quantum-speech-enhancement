"""Bounded supplier waveform manifest validation, independent of ONNX Runtime."""
import hashlib
import json
from math import prod
from pathlib import Path
import re
from ..exceptions import AudioError,ModelUnavailable


def shape_size(shape):
    if not isinstance(shape,list) or not 1<=len(shape)<=4 or any(type(n) is not int or n<=0 for n in shape):
        raise AudioError("ONNX shapes require 1..4 positive static integer dimensions")
    return prod(shape)


def load_manifest(path):
    path=Path(path)
    if not path.is_file() or path.stat().st_size>65536:raise AudioError("Missing or oversized ONNX manifest")
    try:spec=json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError) as exc:raise AudioError("Invalid ONNX JSON manifest") from exc
    required=('name','version','model_path','model_sha256','sample_rate','frame_size','delay_samples','input_name','output_name','input_shape','output_shape')
    if not isinstance(spec,dict) or any(key not in spec for key in required):raise AudioError("ONNX manifest lacks required model/hash/shape/delay fields")
    if spec.get('model_type','waveform')!='waveform':raise AudioError("Feature/spectral models require a dedicated verified adapter")
    if any(not isinstance(spec[key],str) or not 1<=len(spec[key])<=100 for key in ('name','version','input_name','output_name','model_path')):
        raise AudioError("ONNX name/version/path/tensor identifiers must be nonempty bounded strings")
    rate,frame,delay=spec['sample_rate'],spec['frame_size'],spec['delay_samples']
    if type(rate) is not int or rate not in (8000,16000,48000) or type(frame) is not int or not 0<frame<=rate or type(delay) is not int or not 0<=delay<=rate:
        raise AudioError("Invalid ONNX sample rate, frame size or delay")
    if frame*8000%rate or delay*8000%rate:raise AudioError("ONNX frame/delay must align to telephone samples")
    if shape_size(spec['input_shape'])!=frame or shape_size(spec['output_shape'])!=frame:raise AudioError("Waveform tensors must contain exactly one frame")
    states=spec.get('states',[])
    if not isinstance(states,list) or len(states)>16:raise AudioError("ONNX state count exceeds limit")
    inputs={spec['input_name']};outputs={spec['output_name']};total=0
    for state in states:
        if not isinstance(state,dict) or any(k not in state for k in ('input_name','output_name','shape')):raise AudioError("Incomplete recurrent state")
        total+=shape_size(state['shape'])
        for key,existing in (('input_name',inputs),('output_name',outputs)):
            name=state[key]
            if not isinstance(name,str) or not 1<=len(name)<=100 or name in existing:raise AudioError("Duplicate/invalid ONNX tensor identifier")
            existing.add(name)
    if total>1_000_000:raise AudioError("ONNX recurrent state exceeds aggregate limit")
    expected=spec['model_sha256']
    if not isinstance(expected,str) or not re.fullmatch('[0-9a-fA-F]{64}',expected):raise AudioError("model_sha256 must be a complete SHA256 digest")
    model=(path.parent/spec['model_path']).resolve()
    if not model.is_relative_to(path.parent.resolve()):raise AudioError("Model must be inside the manifest directory")
    if not model.is_file() or not 0<model.stat().st_size<=100_000_000:raise ModelUnavailable("ONNX model missing or larger than 100MB local asset limit")
    data=model.read_bytes()
    if hashlib.sha256(data).hexdigest()!=expected.lower():raise ModelUnavailable("ONNX model checksum mismatch")
    return spec,data


def validate_runtime(runtime,spec):
    expected_inputs={spec['input_name']:spec['input_shape'],**{s['input_name']:s['shape'] for s in spec.get('states',[])}}
    expected_outputs={spec['output_name']:spec['output_shape'],**{s['output_name']:s['shape'] for s in spec.get('states',[])}}
    for actual,expected in ((runtime.get_inputs(),expected_inputs),(runtime.get_outputs(),expected_outputs)):
        if {t.name for t in actual}!=set(expected):raise AudioError("ONNX runtime tensor names disagree with manifest")
        for tensor in actual:
            if tensor.type!='tensor(float)' or list(tensor.shape)!=expected[tensor.name]:raise AudioError("ONNX runtime dtype/static shape disagrees with manifest")
