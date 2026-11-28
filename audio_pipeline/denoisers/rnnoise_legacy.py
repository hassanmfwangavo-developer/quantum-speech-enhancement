"""Explicit low-delay development profile; modern RNNoise remains the auto baseline.

Historical ABI and actual verified build, not modified modern lookahead metadata.
Exact pretrained-weight commercial rights remain a startup approval gate.
"""
import ctypes
import json
import os
from pathlib import Path
import platform
from threading import Lock
import numpy as np
from .base import Denoiser
from .rnnoise import RNNoiseDenoiser, _verify_native
from ..exceptions import ModelUnavailable

ROOT=Path(__file__).resolve().parents[2]
NATIVE_SHA256='428e9302016afa74748eb8e5cc8aefdc3a79e3be827d6b6fc6d7f5f1e0ae3ba8'
NATIVE_BYTES=118272
SOURCE_COMMIT='2938bcf94a2fe3f850df542f5de3996905059c97'
_initialize_tables=Lock()


class LegacyRNNoiseDenoiser(RNNoiseDenoiser):
    name='rnnoise_legacy';version='xiph-2938bcf-zig0.15.2'
    sample_rate=48000;frame_size=480;delay_samples=480
    delay_status='10ms source overlap; actual native correlation479samples with filter phase, conservatively480 retained; full telephone causal benchmark required'

    def __init__(self,path=None):
        self.state=None
        if (platform.system(),platform.machine())!=('Windows','AMD64'):
            raise ModelUnavailable('Legacy rescue artifact verified only on WindowsAMD64; Linux build/execution requires independent verification')
        selected=path or os.environ.get('QUANTUM_RNNOISE_LEGACY_LIBRARY')
        folder=ROOT/'models/rnnoise_legacy'
        if not selected:
            manifest=folder/'runtime.json'
            try:
                if manifest.stat().st_size>65536:raise ValueError('manifest size')
                info=json.loads(manifest.read_text(encoding='utf-8'))
                if info.get('native_sha256')!=NATIVE_SHA256 or info.get('source_commit')!=SOURCE_COMMIT:
                    raise ValueError('manifest identity')
            except (OSError,ValueError) as exc:
                raise ModelUnavailable('Provision the verified legacy development artifact explicitly; no automatic download or baseline replacement') from exc
        self.path=Path(selected) if selected else folder/'rnnoise_legacy.dll'
        try:
            stat=self.path.stat()
            if stat.st_size!=NATIVE_BYTES:raise ValueError('size')
            _verify_native(str(self.path.resolve()),stat.st_mtime_ns,stat.st_size,NATIVE_SHA256)
            self.lib=ctypes.CDLL(str(self.path.resolve()))
            self.lib.rnnoise_get_size.argtypes=[];self.lib.rnnoise_get_size.restype=ctypes.c_int
            if not 0<self.lib.rnnoise_get_size()<100000:raise ValueError('state ABI')
            self.lib.rnnoise_create.argtypes=[ctypes.c_void_p];self.lib.rnnoise_create.restype=ctypes.c_void_p
            self.lib.rnnoise_destroy.argtypes=[ctypes.c_void_p];self.lib.rnnoise_destroy.restype=None
            self.lib.rnnoise_process_frame.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_float),ctypes.POINTER(ctypes.c_float)]
            self.lib.rnnoise_process_frame.restype=ctypes.c_float
            # This exact historical public ABI predates rnnoise_get_frame_size.
            # Frame480 is a constant in the cryptographically pinned source/build.
            self._input=np.empty(480,np.float32);self._output=np.empty(480,np.float32)
            self._input_ptr=self._input.ctypes.data_as(ctypes.POINTER(ctypes.c_float));self._output_ptr=self._output.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            with _initialize_tables:
                self.initialize();self.process_frame(np.zeros(480,np.float32));self.reset()
            self.asset_verified=True
        except (OSError,ValueError,AttributeError) as exc:
            self.close()
            raise ModelUnavailable('Legacy native artifact integrity/ABI initialization failed') from exc

    def get_metadata(self):
        return {**Denoiser.get_metadata(self),'asset_verified':True,'native_sha256':NATIVE_SHA256,'native_bytes':NATIVE_BYTES,
                'source_commit':SOURCE_COMMIT,'build_toolchain':'Approved portable Zig0.15.2 standalone Clang/LLD; two byte-identical builds',
                'development_only':True,'commercial_approval':False,
                'model_weight_license':'Historical embedded weights: explicit commercial provenance/rights review pending; no redistribution approval',
                'selection':'Explicit low-delay development comparison; auto and modern RNNoise unchanged',
                'native_abi':'Historical create/destroy/get_size/process_frame; fixed480sample frames, no modern frame-size getter'}
