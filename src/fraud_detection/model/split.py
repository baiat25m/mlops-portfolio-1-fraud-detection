"""Split by time: train on the past, test on the future."""

import pandas as pd

from fraud_detection.data import schema

CUTOFF = "2020-03-01"  # train: Jan 2019 - Feb 2020, test: Mar - Jun 2020


def time_split(df: pd.DataFrame, cutoff: str = CUTOFF) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rows strictly before `cutoff` go to train, rows on or after it go to test."""
    is_past = df[schema.TIMESTAMP_COLUMN] < pd.Timestamp(cutoff)
    return df[is_past], df[~is_past]
