"""Train the baselines and the champion, choose the threshold, save the artifact.

    uv run python -m fraud_detection.model.train

Every model is fitted on train (2019). The champion and its threshold are chosen on
valid (Jan-Feb 2020). Test (Mar-Jun 2020) is only used for the final report.
Config file: configs/train.yaml, or set TRAIN_CONFIG.
"""

import json
import logging
import os
import sys
from pathlib import Path

import joblib
import lightgbm
import pandas as pd
import sklearn
import yaml
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fraud_detection.data import schema
from fraud_detection.model.evaluate import best_threshold, evaluate
from fraud_detection.model.features import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    build_features,
)
from fraud_detection.model.split import time_split

logger = logging.getLogger("fraud_detection.model.train")


def build_model(name: str, params: dict, seed: int):
    if name == "dummy":
        return DummyClassifier(strategy="prior")
    if name == "logreg":
        return LogisticRegression(class_weight="balanced", max_iter=1000, **params)
    if name == "lightgbm":
        return LGBMClassifier(random_state=seed, verbose=-1, **params)
    raise ValueError(f"unknown model {name!r}")


def build_pipeline(model) -> Pipeline:
    prep = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline([("prep", prep), ("model", model)])


def run(config: dict) -> dict:
    df = pd.read_parquet(config["data"]["clean_path"])
    train_valid, test = time_split(df, config["split"]["test_from"])
    train, valid = time_split(train_valid, config["split"]["valid_from"])
    logger.info("rows: train %s, valid %s, test %s", len(train), len(valid), len(test))

    parts = {"train": train, "valid": valid, "test": test}
    x = {name: build_features(part) for name, part in parts.items()}
    y = {name: part[schema.TARGET_COLUMN].to_numpy() for name, part in parts.items()}
    amt = {name: part["amt"].to_numpy() for name, part in parts.items()}
    fp_cost = config["costs"]["false_positive"]

    results = {}
    for name in config["models"]["compare"]:
        params = config["models"]["params"].get(name, {})
        pipeline = build_pipeline(build_model(name, params, config["seed"]))
        pipeline.fit(x["train"], y["train"])
        proba = {split: pipeline.predict_proba(x[split])[:, 1] for split in ("valid", "test")}
        threshold = best_threshold(y["valid"], proba["valid"], amt["valid"], fp_cost)
        results[name] = {
            "pipeline": pipeline,
            "valid": evaluate(y["valid"], proba["valid"], amt["valid"], threshold, fp_cost),
            "test": evaluate(y["test"], proba["test"], amt["test"], threshold, fp_cost),
        }
        logger.info("%-9s valid %s", name, results[name]["valid"])

    champion = max(results, key=lambda n: results[n]["valid"]["pr_auc"])
    logger.info("champion: %s, test %s", champion, results[champion]["test"])

    metrics = {
        "champion": champion,
        "models": {n: {"valid": r["valid"], "test": r["test"]} for n, r in results.items()},
    }
    save_artifact(Path(config["output"]["model_dir"]), results[champion], champion, config, metrics)
    return metrics


def save_artifact(out_dir: Path, result: dict, name: str, config: dict, metrics: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(result["pipeline"], out_dir / "model.joblib")
    metadata = {
        "model_name": name,
        "threshold": result["valid"]["threshold"],
        "features": FEATURES,
        "costs": config["costs"],
        "split": config["split"],
        "versions": {"sklearn": sklearn.__version__, "lightgbm": lightgbm.__version__},
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    logger.info("artifact saved to %s", out_dir)


def main() -> int:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(levelname)s %(message)s")
    config_path = Path(os.getenv("TRAIN_CONFIG", "configs/train.yaml"))
    config = yaml.safe_load(config_path.read_text())
    run(config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
