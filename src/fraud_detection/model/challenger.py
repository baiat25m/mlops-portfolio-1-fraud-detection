"""A PyTorch challenger to the LightGBM champion, exported to ONNX.

    uv run python -m fraud_detection.model.challenger

Same data, same split, same features, same cost-based threshold as train.py, so the
comparison is fair. The network is trained on train (2019), its threshold is chosen on
valid (Jan-Feb 2020) and it is reported on test (Mar-Jun 2020).

Saved to models/challenger/: prep.joblib (scaling + one-hot), fraudnet.onnx (the network),
metadata.json and metrics.json. Config: the `challenger` section of configs/train.yaml.
"""

import json
import logging
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from fraud_detection.data import schema
from fraud_detection.model.evaluate import best_threshold, evaluate
from fraud_detection.model.features import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    build_features,
)
from fraud_detection.model.split import time_split

logger = logging.getLogger("fraud_detection.model.challenger")


class FraudNet(nn.Module):
    """inputs -> Linear -> ReLU -> ... -> Linear -> 1 logit (a raw score, not a probability)."""

    def __init__(self, n_inputs: int, hidden: list[int]):
        super().__init__()
        layers: list[nn.Module] = []
        size = n_inputs
        for width in hidden:
            layers += [nn.Linear(size, width), nn.ReLU()]
            size = width
        layers.append(nn.Linear(size, 1))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def build_prep() -> ColumnTransformer:
    """The same preprocessing as train.py, but with a dense output: networks need plain arrays."""
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def train_net(x: np.ndarray, y: np.ndarray, settings: dict, seed: int) -> FraudNet:
    torch.manual_seed(seed)
    model = FraudNet(x.shape[1], settings["hidden"])
    loader = DataLoader(
        TensorDataset(torch.tensor(x), torch.tensor(y, dtype=torch.float32).unsqueeze(1)),
        batch_size=settings["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"])
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
        logger.info("epoch %d/%d  loss %.5f", epoch, settings["epochs"], total / len(x))
    return model


def predict_proba(model: FraudNet, x: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.inference_mode():
        return torch.sigmoid(model(torch.from_numpy(x))).squeeze(1).numpy()


def export_onnx(model: FraudNet, n_inputs: int, path: Path) -> None:
    """Export the network so serving needs only onnxruntime, not PyTorch."""
    model.eval()
    torch.onnx.export(
        model,
        (torch.zeros(1, n_inputs),),
        path,
        input_names=["features"],
        output_names=["logit"],
        dynamic_shapes=({0: torch.export.Dim("batch")},),  # any number of rows
    )


def onnx_predict_proba(path: Path, x: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(str(path))
    (logits,) = session.run(None, {"features": x})
    return 1 / (1 + np.exp(-logits[:, 0]))


def run(config: dict) -> dict:
    settings = config["challenger"]
    df = pd.read_parquet(config["data"]["clean_path"])
    train_valid, test = time_split(df, config["split"]["test_from"])
    train, valid = time_split(train_valid, config["split"]["valid_from"])
    parts = {"train": train, "valid": valid, "test": test}

    prep = build_prep().fit(build_features(train))
    x = {
        name: prep.transform(build_features(part)).astype(np.float32)
        for name, part in parts.items()
    }
    y = {name: part[schema.TARGET_COLUMN].to_numpy() for name, part in parts.items()}
    amt = {name: part["amt"].to_numpy() for name, part in parts.items()}
    fp_cost = config["costs"]["false_positive"]

    model = train_net(x["train"], y["train"], settings, config["seed"])

    out_dir = Path(settings["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "fraudnet.onnx"
    export_onnx(model, x["train"].shape[1], onnx_path)

    proba = {split: onnx_predict_proba(onnx_path, x[split]) for split in ("valid", "test")}
    max_diff = float(np.abs(proba["valid"] - predict_proba(model, x["valid"])).max())
    logger.info("ONNX vs PyTorch: largest difference %.2e", max_diff)

    threshold = best_threshold(y["valid"], proba["valid"], amt["valid"], fp_cost)
    metrics = {
        "valid": evaluate(y["valid"], proba["valid"], amt["valid"], threshold, fp_cost),
        "test": evaluate(y["test"], proba["test"], amt["test"], threshold, fp_cost),
        "onnx_vs_pytorch_max_diff": max_diff,
    }
    logger.info("challenger valid %s", metrics["valid"])
    logger.info("challenger test  %s", metrics["test"])

    joblib.dump(prep, out_dir / "prep.joblib")
    metadata = {
        "model_name": "pytorch_fraudnet",
        "threshold": threshold,
        "features": FEATURES,
        "n_inputs": int(x["train"].shape[1]),
        "settings": settings,
        "versions": {"torch": torch.__version__, "onnxruntime": ort.__version__},
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    logger.info("challenger saved to %s", out_dir)
    return metrics


def main() -> int:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(levelname)s %(message)s")
    logging.getLogger("onnxscript").setLevel(logging.WARNING)  # the exporter is chatty
    config = yaml.safe_load(Path(os.getenv("TRAIN_CONFIG", "configs/train.yaml")).read_text())
    run(config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
