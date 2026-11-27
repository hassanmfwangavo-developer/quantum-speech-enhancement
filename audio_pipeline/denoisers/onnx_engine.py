"""Explicit waveform/state contract for a future locally exported CPU model."""
import json
from pathlib import Path
import numpy as np
from .base import Denoiser
from ..exceptions import AudioError,ModelUnavailable
from .onnx_contract import load_manifest,validate_runtime


class ONNXDenoiser(Denoiser):
    neural=True
    def __init__(self, manifest):
        if not manifest:
            raise ModelUnavailable("ONNX requires a local JSON model manifest")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ModelUnavailable("Optional onnxruntime CPU dependency is not installed") from exc
        p=Path(manifest); self.spec,model_bytes=load_manifest(p)
        self.name,self.version=self.spec['name'],self.spec['version']
        self.sample_rate,self.frame_size=self.spec['sample_rate'],self.spec['frame_size']
        self.delay_samples=self.spec['delay_samples']
        options=ort.SessionOptions(); options.intra_op_num_threads=1; options.inter_op_num_threads=1
        try:
            # Passing bytes forbids implicit external-data file resolution.
            self.runtime=ort.InferenceSession(model_bytes,sess_options=options,providers=['CPUExecutionProvider'])
        except Exception as exc:raise ModelUnavailable(f"ONNX CPU initialization failed: {exc}") from exc
        validate_runtime(self.runtime,self.spec)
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
        if np.shape(frame)!=(self.frame_size,) or not np.isfinite(frame).all():raise AudioError("Invalid ONNX input frame")
        feeds={self.spec['input_name']:np.asarray(frame,np.float32).reshape(self.spec['input_shape']),**self.states}
        names=[self.spec['output_name']]+[s['output_name'] for s in self.spec.get('states',[])]
        try:outputs=self.runtime.run(names,feeds)
        except Exception as exc:raise ModelUnavailable(f"ONNX CPU inference failed: {exc}") from exc
        if len(outputs)!=len(names):raise AudioError("ONNX output count disagrees with manifest")
        if outputs[0].dtype!=np.float32 or list(outputs[0].shape)!=self.spec['output_shape'] or not np.isfinite(outputs[0]).all():raise AudioError("Invalid ONNX output dtype/shape/samples")
        pending={}
        for spec,value in zip(self.spec.get('states',[]),outputs[1:]):
            if value.dtype!=np.float32 or list(value.shape)!=spec['shape'] or not np.isfinite(value).all(): raise AudioError("Invalid recurrent state from model")
            pending[spec['input_name']]=value
        self.states.update(pending)
        return outputs[0].reshape(-1)

    def get_metadata(self):
        return {**super().get_metadata(),"model_sha256":self.spec['model_sha256'],"model_type":"waveform",
                "provider":"CPUExecutionProvider","actual_supplier_model_verified":False}
