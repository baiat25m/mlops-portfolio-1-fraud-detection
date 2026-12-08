import pandas as pd

from fraud_detection.data import schema
from fraud_detection.model.errors import label_errors, recall_by


def make_fraud_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            schema.TIMESTAMP_COLUMN: pd.to_datetime(
                ["2020-03-02 01:00:00", "2020-03-02 14:00:00", "2020-03-03 23:00:00"]
            ),
            "amt": [900.0, 20.0, 300.0],
            "category": ["shopping_net", "food_dining", "shopping_net"],
            schema.TARGET_COLUMN: [1, 1, 1],
        }
    )


def test_label_errors_adds_bands():
    labelled = label_errors(make_fraud_rows(), pd.Series([1, 0, 1]))
    assert labelled["amount_band"].astype(str).tolist() == ["$500-1000", "< $50", "$200-500"]
    assert labelled["time_of_day"].astype(str).tolist() == ["night", "afternoon", "night"]


def test_recall_by_category_counts_misses_and_money():
    labelled = label_errors(make_fraud_rows(), pd.Series([1, 0, 1]))
    table = recall_by(labelled, "category")
    assert table.loc["shopping_net", "recall"] == 1.0
    assert table.loc["food_dining", "recall"] == 0.0
    assert table.loc["food_dining", "missed_usd"] == 20.0
