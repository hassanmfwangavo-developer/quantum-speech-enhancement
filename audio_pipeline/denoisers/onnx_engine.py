"""Explicit waveform/state contract for a future locally exported CPU model."""
import json
from pathlib import Path
import numpy as np
from .base import Denoiser
from ..exceptions import AudioError,ModelUnavailable


class ONNXDenoiser(Denoiser):
    neural=True
    def __init__(self, manifest):
        if not manifest:
            raise ModelUnavailable("ONNX requires a local JSON model manifest")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ModelUnavailable("Optional onnxruntime CPU dependency is not installed") from exc
        p=Path(manifest); self.spec=json.loads(p.read_text(encoding="utf-8"))
        for key in ("name","version","sample_rate","frame_size","input_name","output_name","input_shape","output_shape","delay_samples","model_path"):
            if key not in self.spec: raise AudioError(f"ONNX manifest missing {key}")
        self.name,self.version=self.spec['name'],self.spec['version']
        self.sample_rate,self.frame_size=self.spec['sample_rate'],self.spec['frame_size']
        self.delay_samples=self.spec['delay_samples']
        if self.sample_rate not in (8000,16000,48000) or self.frame_size<=0 or self.frame_size>self.sample_rate or self.delay_samples<0 or self.delay_samples>self.sample_rate:
            raise AudioError("ONNX rate/frame/delay outside supported limits")
        for shape in (self.spec['input_shape'],self.spec['output_shape']):
            if not shape or any(not isinstance(n,int) or n<=0 for n in shape):
                raise AudioError("ONNX waveform dimensions must be positive static integers")
        if np.prod(self.spec['input_shape'])!=self.frame_size or np.prod(self.spec['output_shape'])!=self.frame_size:
            raise AudioError("ONNX waveform tensors must contain exactly one frame")
        if (self.frame_size*8000)%self.sample_rate or (self.delay_samples*8000)%self.sample_rate:
            raise AudioError("ONNX frames and model delay must align to telephone samples")
        options=ort.SessionOptions(); options.intra_op_num_threads=1; options.inter_op_num_threads=1
        self.runtime=ort.InferenceSession(str((p.parent/self.spec['model_path']).resolve()),sess_options=options,providers=['CPUExecutionProvider'])
        self.delay_status="model-supplier declared, requires measurement"
        self.reset()

    def reset(self):
        self.states={}
        total=0
        for state in self.spec.get('states',[]):
            shape=state['shape']
            total+=int(np.prod(shape))
            if any(not isinstance(n,int) or n<=0 for n in shape) or total>1_000_000:
                raise AudioError("ONNX recurrent state exceeds limit")
            self.states[state['input_name']]=np.zeros(shape,np.float32)

    def process_frame(self,frame):
        feeds={self.spec['input_name']:np.asarray(frame,np.float32).reshape(self.spec['input_shape']),**self.states}
        names=[self.spec['output_name']]+[s['output_name'] for s in self.spec.get('states',[])]
        outputs=self.runtime.run(names,feeds)
        for spec,value in zip(self.spec.get('states',[]),outputs[1:]):
            if list(value.shape)!=spec['shape'] or not np.isfinite(value).all(): raise AudioError("Invalid recurrent state from model")
            self.states[spec['input_name']]=value
        if list(outputs[0].shape)!=self.spec['output_shape']: raise AudioError("Invalid ONNX output shape")
        return outputs[0].reshape(-1)
