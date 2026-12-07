"""Enhancement systems under comparison. Every system maps 8 kHz float32 -> 8 kHz float32
of the SAME length and alignment (known algorithmic delays are compensated), so
intrusive metrics are fair.

Spec strings (CLI --systems):
    raw                                  no processing (the "Today (before)" baseline)
    rnnoise                              RNNoise via pyrnnoise (48 kHz, delay-compensated)
    df3                                  off-the-shelf DeepFilterNet3
    df3:atten=15                         ... with a 15 dB attenuation limit
    df3:la0=1                            ... lookahead-0 variant (20 ms latency), no fine-tuning
    df:dir=models/ft_v1,atten=20,name=ft_v1   a fine-tuned model directory
"""
from __future__ import annotations

import tempfile

import numpy as np
from scipy.signal import resample_poly

TEL_SR = 8000


class Enhancer:
    name = "base"
    latency_ms = 0.0

    def __call__(self, x8: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def describe(self) -> dict:
        return {"name": self.name, "algorithmic_latency_ms": self.latency_ms}


class Raw(Enhancer):
    name = "raw"

    def __call__(self, x8):
        return x8.astype(np.float32, copy=True)


class RNNoiseEnh(Enhancer):
    """RNNoise runs at 48 kHz on 10 ms frames. Measured output delay: 2 frames
    (960 samples @ 48 kHz = 20 ms), compensated here."""
    name = "rnnoise"
    DELAY_48K = 960
    latency_ms = 20.0

    def __call__(self, x8):
        from pyrnnoise.rnnoise import FRAME_SIZE, create, destroy, process_mono_frame

        x48 = resample_poly(x8, 6, 1).astype(np.float32)
        x48 = np.concatenate([x48, np.zeros(self.DELAY_48K + FRAME_SIZE, np.float32)])
        st = create()
        try:
            out = [process_mono_frame(st, np.clip(x48[i:i + FRAME_SIZE], -1, 1))[0]
                   for i in range(0, len(x48), FRAME_SIZE)]
        finally:
            destroy(st)
        y48 = np.concatenate(out).astype(np.float32) / 32767
        y48 = y48[self.DELAY_48K:self.DELAY_48K + len(x8) * 6]
        return resample_poly(y48, 1, 6).astype(np.float32)[: len(x8)]


class DeepFilter(Enhancer):
    def __init__(self, model_dir: str | None = None, atten: float | None = None,
                 la0: bool = False, name: str | None = None):
        from training.finetune import dfwrap as W

        self._W = W
        base = model_dir or W.base_model_dir()
        if la0:
            base = W.make_variant_dir(base, tempfile.mkdtemp(prefix="dfla0_") + "/m", 0, 0)
        self.model, self.st, info = W.load(base)
        self.model = self.model.to("cpu").eval()
        self.atten = atten
        self.latency_ms = info["algorithmic_latency_ms"]
        default = "df3" if model_dir is None else "df"
        self.name = name or (default + (f"_atten{atten:g}" if atten else "") + ("_la0" if la0 else ""))

    def __call__(self, x8):
        return self._W.enhance_8k(self.model, self.st, x8.astype(np.float32), self.atten)


def parse_spec(spec: str) -> Enhancer:
    kind, _, rest = spec.partition(":")
    kw = dict(p.split("=", 1) for p in rest.split(",") if p) if rest else {}
    if kind == "raw":
        return Raw()
    if kind == "rnnoise":
        return RNNoiseEnh()
    if kind in ("df3", "df"):
        if kind == "df" and "dir" not in kw:
            raise ValueError("df system needs dir=<model_dir>")
        return DeepFilter(model_dir=kw.get("dir"),
                          atten=float(kw["atten"]) if "atten" in kw else None,
                          la0=kw.get("la0", "0") in ("1", "true", "yes"),
                          name=kw.get("name"))
    raise ValueError(f"unknown system spec {spec!r}")
