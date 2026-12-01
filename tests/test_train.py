"""Smoke test: the whole train -> artifact -> predict path runs on small synthetic data."""

import json

import numpy as np
import pandas as pd
import pytest

from fraud_detection.data import schema
from fraud_detection.model.predict import score
from fraud_detection.model.train import run


@pytest.fixture
def clean_data(tmp_path):
    rng = np.random.default_rng(0)
    n = 3000
    times = pd.Timestamp("2019-01-01") + pd.to_timedelta(rng.integers(0, 545 * 86_400, n), "s")
    amt = rng.gamma(2.0, 40.0, n).round(2) + 1
    night = (times.hour >= 22) | (times.hour < 4)
    is_fraud = ((amt > 150) & night) | (rng.random(n) < 0.01)
    df = pd.DataFrame(
        {
            schema.TIMESTAMP_COLUMN: times,
            schema.ID_COLUMN: [f"tx{i}" for i in range(n)],
            "amt": amt,
            "city_pop": rng.integers(100, 100_000, n),
            "lat": 40.0,
            "long": -90.0,
            "merch_lat": 40.0 + rng.normal(0, 0.5, n),
            "merch_long": -90.0 + rng.normal(0, 0.5, n),
            "category": rng.choice(["grocery_pos", "shopping_net", "gas_transport"], n),
            schema.TARGET_COLUMN: is_fraud.astype(int),
        }
    )
    path = tmp_path / "clean.parquet"
    df.to_parquet(path)
    return df, path


def test_train_saves_artifact_and_predict_uses_it(tmp_path, clean_data):
    df, path = clean_data
    config = {
        "seed": 0,
        "data": {"clean_path": str(path)},
        "split": {"valid_from": "2020-01-01", "test_from": "2020-03-01"},
        "models": {
            "compare": ["dummy", "logreg", "lightgbm"],
            "params": {"lightgbm": {"n_estimators": 50}},
        },
        "costs": {"false_positive": 5.0},
        "output": {"model_dir": str(tmp_path / "model")},
    }

    metrics = run(config)

    model_dir = tmp_path / "model"
    assert {p.name for p in model_dir.iterdir()} == {
        "model.joblib",
        "metadata.json",
        "metrics.json",
    }
    assert metrics["champion"] != "dummy"
    assert set(metrics["models"]) == {"dummy", "logreg", "lightgbm"}
    saved = json.loads((model_dir / "metrics.json").read_text())
    assert saved["champion"] == metrics["champion"]

    scores = score(df.head(20), model_dir)
    assert list(scores.columns) == [schema.ID_COLUMN, "fraud_proba", "is_flagged"]
    assert scores["fraud_proba"].between(0, 1).all()
