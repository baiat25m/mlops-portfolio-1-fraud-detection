"""Smoke test: the whole train -> artifact -> predict path runs on small synthetic data."""

import json
from pathlib import Path

from fraud_detection.data import schema
from fraud_detection.model.predict import score


def test_train_saves_artifact_and_predict_uses_it(clean_data, trained_model_dir):
    df, _ = clean_data
    model_dir = Path(trained_model_dir)

    assert {p.name for p in model_dir.iterdir()} == {
        "model.joblib",
        "metadata.json",
        "metrics.json",
    }
    metrics = json.loads((model_dir / "metrics.json").read_text())
    assert metrics["champion"] != "dummy"
    assert set(metrics["models"]) == {"dummy", "logreg", "lightgbm"}

    scores = score(df.head(20), model_dir)
    assert list(scores.columns) == [schema.ID_COLUMN, "fraud_proba", "is_flagged"]
    assert scores["fraud_proba"].between(0, 1).all()
