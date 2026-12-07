"""Torch-free runtime for an exported model (see export_onnx.py). For the pipeline.

    from training.finetune.onnx_enhance import OnnxEnhancer
    enh = OnnxEnhancer("path/to/onnx/ft_v1_la0")       # folder with model.onnx + config.ini
    out_8k = enh.enhance_8k(audio_8k, atten_lim_db=10)  # float32 mono 8 kHz in, same length out

Needs only: numpy, scipy, onnxruntime, deepfilterlib (`libdf`). CPU, offline.
Chain (same as training/evaluation): 8 kHz -> resample_poly x6 -> 48 kHz -> STFT + features
(libdf) -> ONNX network -> attenuation limit -> inverse STFT (libdf) -> /6 -> 8 kHz.

This processes a whole clip (offline). Live calls need a streaming version that keeps the
network state between chunks; that is the next step, agreed with Pipeline/Integration.
"""
from __future__ import annotations

import configparser
import math
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

TEL_SR, UP = 8000, 6


class OnnxEnhancer:
    def __init__(self, folder: str | Path, threads: int = 1):
        import onnxruntime as ort
        from libdf import DF

        folder = Path(folder)
        cp = configparser.ConfigParser()
        cp.read(folder / "config.ini")
        d, n = cp["df"], cp["deepfilternet"]
        self.sr, self.fft, self.hop = int(d["sr"]), int(d["fft_size"]), int(d["hop_size"])
        self.nb_df = int(d["nb_df"])
        assert self.sr == TEL_SR * UP, f"expected a 48 kHz model, got {self.sr}"
        self.st = DF(sr=self.sr, fft_size=self.fft, hop_size=self.hop, nb_bands=int(d["nb_erb"]),
                     min_nb_erb_freqs=int(d.get("min_nb_erb_freqs", 2)))
        # feature normalisation decay, as df.utils.get_norm_alpha (rounded the same way)
        a_ = math.exp(-(self.hop / self.sr) / float(d.get("norm_tau", 1)))
        prec, a = 3, 1.0
        while a >= 1.0:
            a, prec = round(a_, prec), prec + 1
        self.alpha = a
        la = max(int(d.get("df_lookahead", 0)), int(n.get("conv_lookahead", 0)))
        self.latency_ms = 1000 * (self.fft + la * self.hop) / self.sr
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
        self.sess = ort.InferenceSession(str(folder / "model.onnx"), so, providers=["CPUExecutionProvider"])

    def _features(self, x48: np.ndarray):
        from libdf import erb, erb_norm, unit_norm
        spec = self.st.analysis(x48[None])                                   # [1, T, F] complex64
        feat_erb = erb_norm(erb(spec, self.st.erb_widths()), self.alpha)[:, None]   # [1,1,T,E]
        feat_spec = unit_norm(spec[..., : self.nb_df], self.alpha)[:, None]         # [1,1,T,Fdf]
        real = lambda z: np.stack([z.real, z.imag], -1).astype(np.float32)          # noqa: E731
        return spec, real(spec[:, None]), feat_erb.astype(np.float32), real(feat_spec)

    def enhance_48k(self, x48: np.ndarray, atten_lim_db: float | None = 10.0) -> np.ndarray:
        n = len(x48)
        x = np.concatenate([x48.astype(np.float32), np.zeros(self.fft, np.float32)])
        self.st.reset()                                    # every clip starts from a clean state
        spec_c, spec, feat_erb, feat_spec = self._features(x)
        enh = self.sess.run(None, {"spec": spec, "feat_erb": feat_erb, "feat_spec": feat_spec})[0]
        enh = (enh[..., 0] + 1j * enh[..., 1])[:, 0]      # [1, T, F] complex
        if atten_lim_db is not None and abs(atten_lim_db) > 0:
            lim = 10 ** (-abs(atten_lim_db) / 20)
            enh = spec_c * lim + enh * (1 - lim)
        y = self.st.synthesis(enh.astype(np.complex64))[0]
        d = self.fft - self.hop                            # STFT/ISTFT delay, as df.enhance
        return y[d: n + d]

    def enhance_8k(self, x8: np.ndarray, atten_lim_db: float | None = 10.0) -> np.ndarray:
        x48 = resample_poly(np.asarray(x8, np.float32), UP, 1).astype(np.float32)
        y48 = self.enhance_48k(x48, atten_lim_db)
        return resample_poly(y48, 1, UP).astype(np.float32)[: len(x8)]
