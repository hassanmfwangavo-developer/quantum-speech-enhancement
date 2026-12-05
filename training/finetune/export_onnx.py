"""Export a (fine-tuned) DeepFilterNet3 model dir to ONNX, and check it matches PyTorch.

    python -m training.finetune.export_onnx --model models/ft_v1_la0 --out models/onnx/ft_v1_la0

    -> out/model.onnx     the network: (spec, feat_erb, feat_spec) -> enhanced spec, one graph
    -> out/config.ini     copied from the model dir (STFT / ERB / normalisation settings)
    -> out/export.json    source checkpoint, latency, sha256, the parity check result

Only the neural network is in ONNX. The STFT, the features and the inverse STFT stay in libdf
(the DeepFilterNet Rust library, `pip install deepfilterlib`), exactly as in PyTorch inference.
So runtime needs: numpy, scipy, onnxruntime, deepfilterlib; no torch. See onnx_enhance.py.

Why a wrapper: DeepFilterNet's deep-filter step uses complex tensors (view_as_complex), which
ONNX can't represent. ExportDfNet does the same arithmetic on (real, imag) pairs; the script
checks that it equals the original model before and after export.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import df_compat  # noqa: F401  (must precede df imports)
from . import dfwrap as W

INPUTS, OUTPUT = ["spec", "feat_erb", "feat_spec"], "enh"


class ExportDfNet(nn.Module):
    """DfNet (DeepFilterNet3) inference forward with real-valued arithmetic only.

    Same as df.deepfilternet3.DfNet.forward with run_erb = run_df = True,
    lsnr_dropout = False, mask post-filter off (asserted)."""

    def __init__(self, m: nn.Module):
        super().__init__()
        assert not m.lsnr_droput, "lsnr_dropout must be off for export"
        assert not m.post_filter and not m.mask.post_filter, "mask post-filter must be off"
        assert m.run_erb and m.run_df
        self.enc, self.erb_dec, self.df_dec = m.enc, m.erb_dec, m.df_dec
        self.pad_feat, self.mask, self.df_out_transform = m.pad_feat, m.mask, m.df_out_transform
        self.nb_df, self.order, self.la = m.nb_df, m.df_order, m.df_op.lookahead

    def forward(self, spec: Tensor, feat_erb: Tensor, feat_spec: Tensor) -> Tensor:
        feat_spec = feat_spec.squeeze(1).permute(0, 3, 1, 2)
        e0, e1, e2, e3, emb, c0, _ = self.enc(self.pad_feat(feat_erb), self.pad_feat(feat_spec))
        spec_m = self.mask(spec, self.erb_dec(emb, e3, e2, e1, e0))   # [B,1,T,F,2]
        coefs = self.df_out_transform(self.df_dec(emb, c0))            # [B,O,T,Fdf,2]
        # deep filter on the first nb_df bins: y[t] = sum_n x[t - (O-1-la) + n] * c_n[t]
        x = F.pad(spec[:, :, :, : self.nb_df], (0, 0, 0, 0, self.order - 1 - self.la, self.la))
        T = spec.shape[2]
        yr = yi = None
        for n in range(self.order):
            xs = x[:, :, n: n + T]                                     # [B,1,T,Fdf,2]
            c = coefs[:, n: n + 1]                                     # [B,1,T,Fdf,2]
            r = xs[..., 0] * c[..., 0] - xs[..., 1] * c[..., 1]
            i = xs[..., 0] * c[..., 1] + xs[..., 1] * c[..., 0]
            yr, yi = (r, i) if yr is None else (yr + r, yi + i)
        low = torch.stack([yr, yi], dim=-1)
        return torch.cat([low, spec_m[:, :, :, self.nb_df:]], dim=3)


def _test_audio(seconds: float, seed: int) -> np.ndarray:
    """Speech-like 8 kHz test signal (harmonics with pitch movement, syllable envelope, noise).
    Synthetic on purpose: parity checks never touch QI or customer audio."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * W.TEL_SR)) / W.TEL_SR
    f0 = 110 + 80 * rng.random() + 40 * np.sin(2 * np.pi * 0.7 * t)
    ph = 2 * np.pi * np.cumsum(f0) / W.TEL_SR
    v = sum(np.sin(k * ph) / k for k in range(1, 20)) * np.clip(np.sin(2 * np.pi * 3.3 * t), 0, None)
    return (0.15 * v + 0.03 * rng.standard_normal(len(t))).astype(np.float32)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


@torch.no_grad()
def export(model_dir: str, out: Path, opset: int = 17, atten_lim_db: float = 10.0, log=print) -> dict:
    from df.enhance import df_features
    model, st, info = W.load(model_dir)
    model = model.to("cpu").eval()
    wrap = ExportDfNet(model).eval()

    # 1. the real-valued wrapper equals the original model
    x48 = torch.from_numpy(W.up(_test_audio(2.0, 0)))[None]
    spec, ef, sf = df_features(x48, st, wrap.nb_df)
    ref = model(spec.clone(), ef, sf)[0]
    got = wrap(spec.clone(), ef, sf)
    d_wrap = float((ref - got).abs().max())
    log(f"wrapper vs DfNet: max |diff| = {d_wrap:.2e}")
    assert d_wrap < 1e-5, "wrapper does not match the original model"

    # 2. export (TorchScript exporter; dynamic time axis)
    out.mkdir(parents=True, exist_ok=True)
    onnx_path = out / "model.onnx"
    torch.onnx.export(wrap, (spec.clone(), ef, sf), str(onnx_path), input_names=INPUTS,
                      output_names=[OUTPUT], opset_version=opset, dynamo=False,
                      dynamic_axes={k: {2: "T"} for k in INPUTS + [OUTPUT]})
    shutil.copy(Path(model_dir) / "config.ini", out / "config.ini")

    # 3. parity on the deployment chain: ONNX Runtime vs PyTorch enhance_8k, several lengths
    from .onnx_enhance import OnnxEnhancer
    enh = OnnxEnhancer(out)
    checks = []
    for sec, seed in ((0.5, 1), (3.0, 2), (10.0, 3)):
        x8 = _test_audio(sec, seed)
        a = W.enhance_8k(model, st, x8, atten_lim_db=atten_lim_db)
        b = enh.enhance_8k(x8, atten_lim_db=atten_lim_db)
        assert a.shape == b.shape == x8.shape
        err = float(np.abs(a - b).max())
        snr = float(10 * np.log10(np.sum(a ** 2) / max(np.sum((a - b) ** 2), 1e-30)))
        checks.append({"seconds": sec, "max_abs_diff": err, "parity_snr_db": round(snr, 1)})
        log(f"  {sec:>4} s: max |torch - onnx| = {err:.2e}, parity SNR {snr:.0f} dB")
    ok = all(c["max_abs_diff"] < 1e-4 for c in checks)

    best =sorted(Path(model_dir, "checkpoints").glob("*.ckpt.best"),
                  key=lambda p: int(p.name.split("_")[1].split(".")[0]))[-1].name
    meta = {"source_model_dir": str(model_dir), "source_checkpoint": best,
            "algorithmic_latency_ms": info["algorithmic_latency_ms"], "params": info["params"],
            "opset": opset, "torch": torch.__version__, "recommended_atten_lim_db": atten_lim_db,
            "onnx_sha256": sha256(onnx_path), "onnx_bytes": onnx_path.stat().st_size,
            "wrapper_max_abs_diff": d_wrap, "parity": checks, "parity_pass": ok}
    (out / "export.json").write_text(json.dumps(meta, indent=2) + "\n")
    log(f"{'PASS' if ok else 'FAIL'}: {onnx_path} ({meta['onnx_bytes'] / 1e6:.1f} MB), "
        f"from {best}, {info['algorithmic_latency_ms']:.0f} ms")
    if not ok:
        raise SystemExit("ONNX output does not match PyTorch (see export.json)")
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="DeepFilterNet model dir (config.ini + checkpoints/)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--atten", type=float, default=10.0, help="attenuation limit used in the parity check")
    a = ap.parse_args(argv)
    export(a.model, a.out, a.opset, a.atten)


if __name__ == "__main__":
    main()
