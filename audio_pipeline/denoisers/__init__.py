from .rnnoise import RNNoiseDenoiser
from .rnnoise_legacy import LegacyRNNoiseDenoiser
from .dsp_fallback import Passthrough,DSPFallback
from .onnx_engine import ONNXDenoiser
from ..exceptions import ModelUnavailable
from ..control import ProcessingControl,ProcessingTimeout,ProcessingCancelled
import numpy as np


def create_denoiser(config):
    if config.model in ("auto","rnnoise"):
        return RNNoiseDenoiser(config.model_path)
    if config.model=='rnnoise_legacy':return LegacyRNNoiseDenoiser(config.model_path)
    if config.model=="passthrough": return Passthrough()
    if config.model=="dsp": return DSPFallback()
    if config.model=="onnx": return ONNXDenoiser(config.model_path)
    raise ModelUnavailable("DeepFilterNet executable is file-only; use rnnoise for streaming")


def model_inventory():
    result=[]
    for name in ("rnnoise","deepfilter","rnnoise_legacy"):
        try:
            if name in ("rnnoise","rnnoise_legacy"):
                m=RNNoiseDenoiser() if name=='rnnoise' else LegacyRNNoiseDenoiser()
                try:
                    if not np.isfinite(m.process_frame(np.zeros(480,np.float32))).all(): raise ModelUnavailable("RNNoise probe returned invalid audio")
                    info=m.get_metadata()
                finally:m.close()
            else:
                from .deepfilter import DeepFilterFile
                m=DeepFilterFile(); info=m.get_metadata()
                if not np.isfinite(m.process_audio(np.zeros(480,np.float32),control=ProcessingControl(5))).all(): raise ModelUnavailable("DeepFilterNet probe returned invalid audio")
            result.append({**info,"available":True,"ready":True,"verification":"actual local initialization and inference probe"})
        except (ModelUnavailable,ProcessingTimeout,ProcessingCancelled) as exc:
            result.append({"name":name,"available":False,"ready":False,"reason":str(exc)[:500]})
    result.extend([{"name":"passthrough","neural":False,"available":True,"ready":True},{"name":"dsp","neural":False,"available":True,"ready":True},
                   {"name":"onnx","available":False,"ready":False,"reason":"Requires supplier manifest and compatible local model"}])
    return result
