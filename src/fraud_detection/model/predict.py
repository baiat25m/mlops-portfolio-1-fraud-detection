"""Score new transactions with the saved model.

    uv run python -m fraud_detection.model.predict path/to/transactions.csv

Uses only the saved artifact: the model, its threshold and its feature list.
Writes data/predictions.csv and prints the most suspicious rows.
"""

import json
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd

from fraud_detection.data import schema
from fraud_detection.data.clean import clean
from fraud_detection.data.load import load_raw
from fraud_detection.model.features import build_features

MODEL_DIR = Path("models/latest")
OUTPUT_PATH = Path("data/predictions.csv")

logger = logging.getLogger("fraud_detection.model.predict")


def score(df: pd.DataFrame, model_dir: Path = MODEL_DIR) -> pd.DataFrame:
    """Return trans_num, fraud_proba and is_flagged for every row of clean data."""
    pipeline = joblib.load(model_dir / "model.joblib")
    metadata = json.loads((model_dir / "metadata.json").read_text())

    features = build_features(df)[metadata["features"]]
    proba = pipeline.predict_proba(features)[:, 1]
    return pd.DataFrame(
        {
            schema.ID_COLUMN: df[schema.ID_COLUMN],
            "fraud_proba": proba.round(4),
            "is_flagged": (proba >= metadata["threshold"]).astype(int),
        },
        index=df.index,
    )


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if len(sys.argv) != 2:
        logger.error("usage: python -m fraud_detection.model.predict <transactions.csv>")
        return 1
    cleaned, _ = clean(load_raw(sys.argv[1]))
    scores = score(cleaned)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUTPUT_PATH, index=False)
    flagged = int(scores["is_flagged"].sum())
    logger.info("scored %s rows, flagged %s -> %s", len(scores), flagged, OUTPUT_PATH)
    print(scores.sort_values("fraud_proba", ascending=False).head(5).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
