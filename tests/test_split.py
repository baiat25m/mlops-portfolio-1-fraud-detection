import pandas as pd

from fraud_detection.data import schema
from fraud_detection.model.split import time_split

TS = schema.TIMESTAMP_COLUMN


def make_df() -> pd.DataFrame:
    times = [
        "2020-02-28 10:00:00",
        "2020-02-29 23:59:59",  # one second before the cutoff
        "2020-03-01 00:00:00",  # exactly at the cutoff
        "2020-03-02 09:30:00",
        "2020-06-01 12:00:00",
    ]
    return pd.DataFrame({TS: pd.to_datetime(times), "amt": range(5)})


def test_train_is_past_test_is_future():
    train, test = time_split(make_df(), "2020-03-01")
    cutoff = pd.Timestamp("2020-03-01")
    assert (train[TS] < cutoff).all()
    assert (test[TS] >= cutoff).all()
    assert len(train) == 2 and len(test) == 3  # the row exactly at the cutoff goes to test


def test_no_rows_lost_or_duplicated():
    df = make_df()
    train, test = time_split(df, "2020-03-01")
    assert len(train) + len(test) == len(df)
    assert set(train.index).isdisjoint(test.index)
