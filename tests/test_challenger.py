"""The PyTorch challenger: trains, exports to ONNX, and ONNX gives the same answers."""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="run `uv add torch onnx onnxruntime onnxscript`")

from fraud_detection.model.challenger import (  # noqa: E402
    FraudNet,
    export_onnx,
    onnx_predict_proba,
    predict_proba,
)
from fraud_detection.model.challenger import run as challenger_run  # noqa: E402


def test_fraudnet_outputs_one_logit_per_row():
    model = FraudNet(n_inputs=20, hidden=[16, 8])
    assert tuple(model(torch.zeros(5, 20)).shape) == (5, 1)


def test_onnx_matches_pytorch(tmp_path):
    torch.manual_seed(0)
    model = FraudNet(n_inputs=4, hidden=[8])
    x = np.random.default_rng(0).normal(size=(10, 4)).astype(np.float32)
    path = tmp_path / "net.onnx"
    export_onnx(model, 4, path)
    assert np.allclose(onnx_predict_proba(path, x), predict_proba(model, x), atol=1e-5)
    assert onnx_predict_proba(path, x[:1]).shape == (1,)  # any batch size works


def test_challenger_run_saves_everything(config):
    metrics = challenger_run(config)
    out_dir = Path(config["challenger"]["output_dir"])
    assert {p.name for p in out_dir.iterdir()} >= {
        "fraudnet.onnx",
        "prep.joblib",
        "metadata.json",
        "metrics.json",
    }
    assert metrics["onnx_vs_pytorch_max_diff"] < 1e-4
    assert 0 <= metrics["test"]["pr_auc"] <= 1
    assert (
        json.loads((out_dir / "metadata.json").read_text())["n_inputs"] == 9
    )  # 6 numeric + 3 categories
