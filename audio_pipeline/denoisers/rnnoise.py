"""Direct use of the official C ABI in pyrnnoise's platform wheel.

No import of pyrnnoise's audiolab/matplotlib frontend, no FFmpeg, no network.
"""
import ctypes
import importlib.metadata
import os
from pathlib import Path
import platform
import json
from functools import lru_cache
import numpy as np
from .base import Denoiser
from ..exceptions import ModelUnavailable, AudioError
from ..native_assets import digest, ROOT, WINDOWS_NATIVE_SHA


@lru_cache(maxsize=8)
def _verify_native(path, mtime_ns, size, expected):
    if not 0 < size <= 50_000_000 or digest(path) != expected:
        raise ModelUnavailable("RNNoise native asset integrity check failed")
    return True


class RNNoiseDenoiser(Denoiser):
    name = "rnnoise"
    neural = True
    # Current bundled RNNoise: previous STFT frame + delayed_X lookahead.
    delay_samples = 960
    delay_status = "source-derived; impulse/correlation verification required per binary"

    def __init__(self, path=None):
        self.state=None
        selected=path or os.environ.get("QUANTUM_RNNOISE_LIBRARY")
        provisioned=ROOT/"models"/"rnnoise"
        self.asset_verified=False
        try:
            filename={"Windows":"rnnoise.dll","Linux":"librnnoise.so","Darwin":"librnnoise.dylib"}[platform.system()]
            if selected:
                self.path=Path(selected); self.version="custom-unverified"
            elif (provisioned/"runtime.json").is_file():
                if (provisioned/"runtime.json").stat().st_size>65536: raise ModelUnavailable("Invalid RNNoise asset manifest size")
                metadata=json.loads((provisioned/"runtime.json").read_text(encoding="utf-8"))
                self.path=provisioned/filename; self.version=metadata['provider_version']
                expected=metadata['native_sha256']
                if metadata['filename']!=filename or (platform.system()=="Windows" and expected!=WINDOWS_NATIVE_SHA):
                    raise ModelUnavailable("RNNoise asset identity differs from the verified binary")
                stat=self.path.stat()
                self.asset_verified=_verify_native(str(self.path.resolve()),stat.st_mtime_ns,stat.st_size,expected)
            else:
                dist=importlib.metadata.distribution("pyrnnoise")
                self.version=dist.version; self.path=Path(dist.locate_file("pyrnnoise/"+filename))
        except (importlib.metadata.PackageNotFoundError,KeyError,OSError,ValueError) as exc:
            raise ModelUnavailable("Provision the local native library with scripts/provision_rnnoise.py or configure an explicit library path") from exc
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
            self._input=np.empty(480,np.float32); self._output=np.empty(480,np.float32)
            self._input_ptr=self._input.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            self._output_ptr=self._output.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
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
        if not self.state or np.shape(frame)!=(480,) or not np.isfinite(frame).all() or np.any(np.abs(frame)>4):
            raise AudioError("RNNoise requires an open state and 480 finite normalized samples (FIR overshoot bounded to 4)")
        np.multiply(frame,32768,out=self._input)
        self.last_vad=float(self.lib.rnnoise_process_frame(self.state,self._output_ptr,self._input_ptr))
        return self._output/32768

    def get_metadata(self):
        return {**super().get_metadata(),"asset_verified":self.asset_verified,
                "provisioning":"standalone native asset" if self.asset_verified else "legacy provider or explicit custom path",
                "model_weight_license":"Unclear; adoption/redistribution blocked pending clarification"}

    def reset(self):
        self.initialize()

    def close(self):
        if getattr(self,"state",None):
            self.lib.rnnoise_destroy(self.state)
            self.state=None

    def __del__(self):
        self.close()
