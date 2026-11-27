"""Direct use of the official C ABI in pyrnnoise's platform wheel.

No import of pyrnnoise's audiolab/matplotlib frontend, no FFmpeg, no network.
"""
import ctypes
import importlib.metadata
import os
from pathlib import Path
import platform
import numpy as np
from .base import Denoiser
from ..exceptions import ModelUnavailable, AudioError


class RNNoiseDenoiser(Denoiser):
    name = "rnnoise"
    neural = True
    # Current bundled RNNoise: previous STFT frame + delayed_X lookahead.
    delay_samples = 960
    delay_status = "source-derived; impulse/correlation verification required per binary"

    def __init__(self, path=None):
        try:
            dist=importlib.metadata.distribution("pyrnnoise")
            self.version=dist.version
            filename={"Windows":"rnnoise.dll","Linux":"librnnoise.so","Darwin":"librnnoise.dylib"}[platform.system()]
            self.path=Path(path or os.environ.get("QUANTUM_RNNOISE_LIBRARY") or dist.locate_file("pyrnnoise/"+filename))
        except (importlib.metadata.PackageNotFoundError,KeyError) as exc:
            if not path:
                raise ModelUnavailable("Install pyrnnoise==0.4.6 with --no-deps, or set an explicit library path") from exc
            self.path=Path(path); self.version="custom-unverified"
        try:
            self.lib=ctypes.CDLL(str(self.path.resolve()))
            self.lib.rnnoise_create.argtypes=[ctypes.c_void_p]
            self.lib.rnnoise_create.restype=ctypes.c_void_p
            self.lib.rnnoise_destroy.argtypes=[ctypes.c_void_p]
            self.lib.rnnoise_get_frame_size.restype=ctypes.c_int
            self.lib.rnnoise_process_frame.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_float),ctypes.POINTER(ctypes.c_float)]
            self.lib.rnnoise_process_frame.restype=ctypes.c_float
            if self.lib.rnnoise_get_frame_size()!=480:
                raise ModelUnavailable("RNNoise ABI frame size must be 480")
            self.state=None
            self.initialize()
        except (OSError,AttributeError) as exc:
            raise ModelUnavailable(f"Cannot load RNNoise CPU library: {exc}") from exc

    def initialize(self):
        if getattr(self,"state",None):
            self.close()
        self.state=self.lib.rnnoise_create(None)
        if not self.state:
            raise ModelUnavailable("RNNoise state allocation failed")
        return self

    def process_frame(self, frame):
        if not self.state or np.shape(frame)!=(480,):
            raise AudioError("RNNoise requires an open state and exactly 480 samples")
        x=np.ascontiguousarray(frame,dtype=np.float32)*32768
        y=np.empty_like(x)
        self.last_vad=float(self.lib.rnnoise_process_frame(self.state,y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),x.ctypes.data_as(ctypes.POINTER(ctypes.c_float))))
        return y/32768

    def reset(self):
        self.initialize()

    def close(self):
        if getattr(self,"state",None):
            self.lib.rnnoise_destroy(self.state)
            self.state=None

    def __del__(self):
        self.close()
