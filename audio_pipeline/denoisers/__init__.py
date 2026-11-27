from .rnnoise import RNNoiseDenoiser
from .dsp_fallback import Passthrough,DSPFallback
from .onnx_engine import ONNXDenoiser
from ..exceptions import ModelUnavailable


def create_denoiser(config):
    if config.model in ("auto","rnnoise"):
        return RNNoiseDenoiser(config.model_path)
    if config.model=="passthrough": return Passthrough()
    if config.model=="dsp": return DSPFallback()
    if config.model=="onnx": return ONNXDenoiser(config.model_path)
    raise ModelUnavailable("DeepFilterNet executable is file-only; use rnnoise for streaming")


def model_inventory():
    result=[]
    for name in ("rnnoise","deepfilter"):
        try:
            if name=="rnnoise":
                m=RNNoiseDenoiser(); info=m.get_metadata(); m.close()
            else:
                from .deepfilter import DeepFilterFile
                info=DeepFilterFile().get_metadata()
            result.append({**info,"available":True})
        except ModelUnavailable as exc:
            result.append({"name":name,"available":False,"reason":str(exc)})
    result.extend([{"name":"passthrough","neural":False,"available":True},{"name":"dsp","neural":False,"available":True},
                   {"name":"onnx","available":False,"reason":"Requires supplier manifest and compatible local model"}])
    return result
