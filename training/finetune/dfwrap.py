"""Thin wrapper around DeepFilterNet3 for fine-tuning on the 8 kHz telephone chain.

Chain (must match Gloria's runtime pipeline):
    8 kHz int16 -> float -> resample_poly x6 -> 48 kHz -> DeepFilterNet3 -> /6 -> 8 kHz
"""
from __future__ import annotations

import configparser
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

from . import df_compat  # noqa: F401  (must precede df imports)
from df.enhance import df_features, enhance, init_df, maybe_download_model  # noqa: E402
from df.loss import Istft, MultiResSpecLoss  # noqa: E402

TEL_SR, DF_SR, UP = 8000, 48000, 6


# --------------------------------------------------------------------------- model
def base_model_dir(name: str = "DeepFilterNet3") -> str:
    return maybe_download_model(name)


def make_variant_dir(src: str, dst: str, df_lookahead: int | None = None,
                     conv_lookahead: int | None = None) -> str:
    """Copy a model dir and edit lookahead in its config.ini (weights unchanged:
    lookahead only changes padding, so the checkpoint still loads)."""
    dst_p = Path(dst)
    if dst_p.exists():
        shutil.rmtree(dst_p)
    shutil.copytree(src, dst_p)
    cp = configparser.ConfigParser()
    cp.read(dst_p / "config.ini")
    if df_lookahead is not None:
        cp["df"]["df_lookahead"] = str(df_lookahead)
    if conv_lookahead is not None:
        cp["deepfilternet"]["conv_lookahead"] = str(conv_lookahead)
    with open(dst_p / "config.ini", "w") as f:
        cp.write(f)
    return str(dst_p)


def load(model_dir: str | None = None, epoch="best"):
    """Returns (model, df_state, info). model_dir=None -> off-the-shelf DeepFilterNet3."""
    model_dir = model_dir or base_model_dir()
    model, st, _ = init_df(model_dir, log_file=None, log_level="WARNING", epoch=epoch)
    cp = configparser.ConfigParser()
    cp.read(Path(model_dir) / "config.ini")
    la = max(int(cp["df"].get("df_lookahead", 0)), int(cp["deepfilternet"].get("conv_lookahead", 0)))
    win_ms = 1000 * st.fft_size() / st.sr()
    hop_ms = 1000 * st.hop_size() / st.sr()
    info = {"model_dir": model_dir, "sr": st.sr(), "fft": st.fft_size(), "hop": st.hop_size(),
            "lookahead_frames": la, "algorithmic_latency_ms": win_ms + la * hop_ms,
            "params": sum(p.numel() for p in model.parameters())}
    return model, st, info


# --------------------------------------------------------------------------- audio
def up(x8: np.ndarray) -> np.ndarray:
    return resample_poly(x8, UP, 1).astype(np.float32)


def down(x48: np.ndarray) -> np.ndarray:
    return resample_poly(x48, 1, UP).astype(np.float32)


@torch.no_grad()
def enhance_device_safe(model, st, audio: torch.Tensor, atten_lim_db: float | None = None) -> torch.Tensor:
    """Same as df.enhance.enhance(pad=True), but runs on the MODEL's device.
    df's version always sends features to CUDA when a GPU exists, which breaks CPU models on a
    GPU machine (we keep models on CPU for evaluation, because production is CPU-only)."""
    from df.utils import as_complex  # noqa: E402
    import torch.nn.functional as F

    model.eval()
    dev = next(model.parameters()).device
    if hasattr(model, "reset_h0"):
        model.reset_h0(batch_size=audio.shape[0], device=dev)
    orig_len = audio.shape[-1]
    n_fft, hop = st.fft_size(), st.hop_size()
    audio = F.pad(audio, (0, n_fft))
    nb_df = getattr(model, "nb_df", getattr(model, "df_bins", 96))
    spec, erb_feat, spec_feat = df_features(audio, st, nb_df, device=dev)
    enhanced = as_complex(model(spec.clone(), erb_feat, spec_feat)[0].cpu().squeeze(1))
    if atten_lim_db is not None and abs(atten_lim_db) > 0:
        lim = 10 ** (-abs(atten_lim_db) / 20)
        enhanced = as_complex(spec.squeeze(1).cpu()) * lim + enhanced * (1 - lim)
    out = torch.as_tensor(st.synthesis(enhanced.numpy()))
    d = n_fft - hop
    return out[:, d: orig_len + d]


@torch.no_grad()
def enhance_8k(model, st, x8: np.ndarray, atten_lim_db: float | None = None) -> np.ndarray:
    """Offline reference enhancement on the deployment chain."""
    y48 = enhance_device_safe(model, st, torch.from_numpy(up(x8))[None], atten_lim_db=atten_lim_db)
    return down(y48[0].numpy())[: len(x8)]


# --------------------------------------------------------------------------- training
class TimeDomainLoss(torch.nn.Module):
    """DeepFilterNet3's own training loss (MultiResSpecLoss, gamma .3, factors 500/500),
    computed either at 48 kHz (as originally trained) or after downsampling to 8 kHz
    (what the ASR actually receives)."""

    def __init__(self, st, domain: str = "8k"):
        super().__init__()
        self.domain = domain
        self.istft = Istft(st.fft_size(), st.hop_size(), torch.as_tensor(st.fft_window().copy()))
        ffts = [64, 128, 256, 512] if domain == "8k" else [256, 512, 1024, 2048]
        self.mrs = MultiResSpecLoss(ffts, gamma=0.3, factor=500, f_complex=500)

    def forward(self, enh_spec: torch.Tensor, clean_spec: torch.Tensor) -> torch.Tensor:
        y, s = self.istft(enh_spec.squeeze(1)), self.istft(clean_spec.squeeze(1))
        if self.domain == "8k":
            import torchaudio.functional as AF
            y, s = AF.resample(y, DF_SR, TEL_SR), AF.resample(s, DF_SR, TEL_SR)
        return self.mrs(y, s)


def batch_features(st, model, noisy8: np.ndarray, clean8: np.ndarray, device="cpu"):
    """noisy8/clean8: [B, T] float32 at 8 kHz -> (spec, erb_feat, spec_feat, clean_spec)."""
    nb_df = getattr(model, "nb_df", 96)
    n48 = torch.from_numpy(np.stack([up(x) for x in noisy8]))
    c48 = torch.from_numpy(np.stack([up(x) for x in clean8]))
    spec, erb_feat, spec_feat = df_features(n48, st, nb_df, device=device)
    clean_spec = df_features(c48, st, nb_df, device=device)[0]
    return spec, erb_feat, spec_feat, clean_spec


def rtf_8k(model, st, seconds: float = 10.0, threads: int = 1) -> float:
    """Real-time factor (processing time / audio duration) on CPU, single thread."""
    old = torch.get_num_threads()
    torch.set_num_threads(threads)
    x = (0.05 * np.random.default_rng(0).standard_normal(int(seconds * TEL_SR))).astype(np.float32)
    enhance_8k(model, st, x[:TEL_SR])  # warm-up
    t = time.perf_counter()
    enhance_8k(model, st, x)
    torch.set_num_threads(old)
    return (time.perf_counter() - t) / seconds
