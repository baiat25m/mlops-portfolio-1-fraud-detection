"""Shared test data: small synthetic transactions with a planted pattern, and a trained model.

pytest loads this file automatically, so every test file can use these fixtures by name.
"""

import os

# One OpenMP thread for the whole test run. torch, scikit-learn and LightGBM each bring their own
# OpenMP library; on macOS two copies in one process can crash (segfault) or freeze when they run
# in parallel. Tests use tiny data, so one thread costs nothing. Must run before those imports.
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import pytest

from fraud_detection.data import schema
from fraud_detection.model.train import run as train_run


def make_clean_data(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Clean-looking transactions from 2019 to mid-2020. Large amount at night = fraud."""
    rng = np.random.default_rng(seed)
    times = pd.Timestamp("2019-01-01") + pd.to_timedelta(rng.integers(0, 545 * 86_400, n), "s")
    amt = rng.gamma(2.0, 40.0, n).round(2) + 1
    night = (times.hour >= 22) | (times.hour < 4)
    is_fraud = ((amt > 150) & night) | (rng.random(n) < 0.01)
    return pd.DataFrame(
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


def make_config(clean_path, out_dir) -> dict:
    return {
        "seed": 0,
        "data": {"clean_path": str(clean_path)},
        "split": {"valid_from": "2020-01-01", "test_from": "2020-03-01"},
        "models": {
            "compare": ["dummy", "logreg", "lightgbm"],
            "params": {"lightgbm": {"n_estimators": 50}},
        },
        "costs": {"false_positive": 5.0},
        "output": {"model_dir": str(out_dir / "model")},
        "challenger": {
            "hidden": [16],
            "epochs": 2,
            "batch_size": 256,
            "lr": 0.01,
            "output_dir": str(out_dir / "challenger"),
        },
    }


@pytest.fixture(scope="session")
def clean_data(tmp_path_factory):
    """(DataFrame, parquet path), created once for the whole test run."""
    df = make_clean_data()
    path = tmp_path_factory.mktemp("data") / "clean.parquet"
    df.to_parquet(path)
    return df, path


@pytest.fixture(scope="session")
def config(clean_data, tmp_path_factory):
    _, path = clean_data
    return make_config(path, tmp_path_factory.mktemp("models"))


@pytest.fixture(scope="session")
def trained_model_dir(config):
    """Train once on the synthetic data; return the saved artifact folder."""
    train_run(config)
    return config["output"]["model_dir"]
