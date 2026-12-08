from .rnnoise import RNNoiseDenoiser
from .rnnoise_legacy import LegacyRNNoiseDenoiser
from .dsp_fallback import Passthrough,DSPFallback
from .onnx_engine import ONNXDenoiser
from ..exceptions import ModelUnavailable
from ..control import ProcessingControl,ProcessingTimeout,ProcessingCancelled
import configparser
import os
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
# Run B (ft_v1_la0, 20 ms, best epoch 131): hash-declared bundle with streaming-model.json.
RUNB_DIR=Path(os.getenv('QUANTUM_RUNB_DIR',str(ROOT/'models/experiments/ft_v1_runb_e131')))
_LOAD_ERRORS=(ImportError,OSError,ValueError,RuntimeError,KeyError,TypeError,configparser.Error)


def create_denoiser(config):
    if config.model=='deepfilter_ft_v1_streaming':
        try:
            from .deepfilter_stream import DeepFilterStreamingDenoiser
            return DeepFilterStreamingDenoiser(config.model_path)
        except _LOAD_ERRORS as exc:
            raise ModelUnavailable(f'Stateful ft_v1 requires the isolated CPU runtime and verified local bundle: {exc}') from exc
    if config.model=='deepfilter_runb':
        try:
            from .deepfilter_stream import DeepFilterStreamingDenoiser
            model=DeepFilterStreamingDenoiser(config.model_path or RUNB_DIR)
        except _LOAD_ERRORS as exc:
            raise ModelUnavailable(f'Run B (ft_v1_la0) needs its hash-checked bundle in {RUNB_DIR.name} and the isolated CPU runtime: {exc}') from exc
        model.name='deepfilter_runb'
        return model
    if config.model in ("auto","rnnoise"):
        return RNNoiseDenoiser(config.model_path)
    if config.model=='rnnoise_legacy':return LegacyRNNoiseDenoiser(config.model_path)
    if config.model=="passthrough": return Passthrough()
    if config.model=="dsp": return DSPFallback()
    if config.model=="onnx": return ONNXDenoiser(config.model_path)
    raise ModelUnavailable("DeepFilterNet executable is file-only; use rnnoise for streaming")


def model_inventory():
    result=[]
    for name in ("rnnoise","deepfilter","rnnoise_legacy","deepfilter_ft_v1_experimental","deepfilter_ft_v1_streaming","deepfilter_runb"):
        try:
            if name in ("rnnoise","rnnoise_legacy"):
                m=RNNoiseDenoiser() if name=='rnnoise' else LegacyRNNoiseDenoiser()
                try:
                    if not np.isfinite(m.process_frame(np.zeros(480,np.float32))).all(): raise ModelUnavailable("RNNoise probe returned invalid audio")
                    info=m.get_metadata()
                finally:m.close()
            elif name=='deepfilter':
                from .deepfilter import DeepFilterFile
                m=DeepFilterFile(); info=m.get_metadata()
                if not np.isfinite(m.process_audio(np.zeros(480,np.float32),control=ProcessingControl(5))).all(): raise ModelUnavailable("DeepFilterNet probe returned invalid audio")
            elif name=='deepfilter_ft_v1_experimental':
                from .supplier_file import SupplierFile
                m=SupplierFile();info=m.get_metadata()
                if not np.isfinite(m.process_audio(np.zeros(800,np.float32),control=ProcessingControl(15))).all():raise ModelUnavailable('Supplier probe returned invalid audio')
            else:
                from ..config import PipelineConfig
                m=create_denoiser(PipelineConfig(model=name,fail_safe=False))
                try:
                    for _ in range(4):
                        if not np.isfinite(m.process_frame(np.zeros(480,np.float32))).all():raise ModelUnavailable('Invalid streaming probe audio')
                    info=m.get_metadata()
                finally:m.close()
            result.append({**info,"available":True,"ready":True,"verification":"actual local initialization and inference probe"})
        except (ModelUnavailable,ProcessingTimeout,ProcessingCancelled) as exc:
            result.append({"name":name,"available":False,"ready":False,"reason":str(exc)[:500]})
    result.extend([{"name":"passthrough","neural":False,"available":True,"ready":True},{"name":"dsp","neural":False,"available":True,"ready":True},
                   {"name":"onnx","available":False,"ready":False,"reason":"Requires supplier manifest and compatible local model"}])
    return result
