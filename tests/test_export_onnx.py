import json

import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from training.finetune import dfwrap as W
from training.finetune import export_onnx as E


@pytest.mark.parametrize("lookahead0", [False, True])
def test_onnx_export_matches_pytorch(tmp_path, lookahead0):
    """40 ms (lookahead 2) and 20 ms (lookahead 0) models: ONNX Runtime output equals PyTorch."""
    src = W.base_model_dir()
    if lookahead0:
        src = W.make_variant_dir(src, str(tmp_path / "la0"), df_lookahead=0, conv_lookahead=0)
    meta = E.export(src, tmp_path / "onnx", log=lambda m: None)
    assert meta["parity_pass"] and meta["wrapper_max_abs_diff"] < 1e-5
    assert meta["algorithmic_latency_ms"] == (20.0 if lookahead0 else 40.0)
    saved = json.loads((tmp_path / "onnx" / "export.json").read_text())
    assert saved["onnx_sha256"] == meta["onnx_sha256"]
