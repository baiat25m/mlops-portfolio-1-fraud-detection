"""Error analysis: which fraud does the champion miss?

    uv run python -m fraud_detection.model.errors

Scores the test period (Mar-Jun 2020) with the saved champion and breaks recall down by
category, amount band and time of day. Writes reports/error_analysis.md.
"""

import logging
import os
import sys
from pathlib import Path

import pandas as pd
import yaml

from fraud_detection.data import schema
from fraud_detection.model.predict import score
from fraud_detection.model.split import time_split

REPORT_PATH = Path("reports/error_analysis.md")
AMOUNT_BANDS = [0, 50, 200, 500, 1000, float("inf")]
AMOUNT_LABELS = ["< $50", "$50-200", "$200-500", "$500-1000", "> $1000"]

logger = logging.getLogger("fraud_detection.model.errors")


def label_errors(df: pd.DataFrame, flagged: pd.Series) -> pd.DataFrame:
    """Add the columns the breakdowns need: caught (for fraud rows), amount band, time of day."""
    out = df.assign(flagged=flagged)
    hour = out[schema.TIMESTAMP_COLUMN].dt.hour
    out["amount_band"] = pd.cut(out["amt"], AMOUNT_BANDS, labels=AMOUNT_LABELS, right=False)
    out["time_of_day"] = pd.cut(
        hour,
        [0, 4, 12, 18, 22, 24],
        labels=["night", "morning", "afternoon", "evening", "night"],
        right=False,
        ordered=False,
    )
    return out


def recall_by(fraud: pd.DataFrame, column: str) -> pd.DataFrame:
    """For fraud rows only: how many per group, how many caught, recall, money missed."""
    grouped = fraud.groupby(column, observed=True)
    table = pd.DataFrame(
        {
            "fraud": grouped.size(),
            "caught": grouped["flagged"].sum(),
            "missed_usd": grouped.apply(lambda g: g.loc[g["flagged"] == 0, "amt"].sum()),
        }
    )
    table["recall"] = (table["caught"] / table["fraud"]).round(3)
    return table.sort_values("recall")


def run(config: dict, model_dir: Path = Path("models/latest")) -> dict:
    df = pd.read_parquet(config["data"]["clean_path"])
    _, test = time_split(df, config["split"]["test_from"])
    scores = score(test, model_dir)
    labelled = label_errors(test, scores["is_flagged"])
    fraud = labelled[labelled[schema.TARGET_COLUMN] == 1]
    missed = fraud[fraud["flagged"] == 0]

    summary = {
        "fraud": len(fraud),
        "missed": len(missed),
        "missed_usd": round(float(missed["amt"].sum()), 2),
        "median_missed_amt": round(float(missed["amt"].median()), 2),
        "median_caught_amt": round(float(fraud.loc[fraud["flagged"] == 1, "amt"].median()), 2),
    }
    sections = {
        "category": recall_by(fraud, "category"),
        "amount_band": recall_by(fraud, "amount_band"),
        "time_of_day": recall_by(fraud, "time_of_day"),
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Error analysis: which fraud does the champion miss?",
        "",
        f"Test period, {summary['fraud']:,} fraud transactions: {summary['missed']:,} missed, "
        f"${summary['missed_usd']:,.2f} lost. Median amount: missed "
        f"${summary['median_missed_amt']}, caught ${summary['median_caught_amt']}.",
    ]
    for name, table in sections.items():
        lines += ["", f"## Recall by {name.replace('_', ' ')}", "", table.to_markdown()]
    REPORT_PATH.write_text("\n".join(lines) + "\n")
    logger.info("summary %s", summary)
    logger.info("report written to %s", REPORT_PATH)
    return {"summary": summary, **sections}


def main() -> int:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(levelname)s %(message)s")
    config = yaml.safe_load(Path(os.getenv("TRAIN_CONFIG", "configs/train.yaml")).read_text())
    run(config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
