import pandas as pd
import pytest

from fraud_detection.data import schema
from fraud_detection.model.features import FEATURES, build_features, haversine_km

PERSONAL = ["first", "last", "street", "cc_num", "dob", "trans_num"]


def make_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            schema.TIMESTAMP_COLUMN: pd.to_datetime(["2020-03-02 23:30:00", "2020-03-07 12:00:00"]),
            "amt": [0.0, 99.0],
            "city_pop": [1000, 1000],
            "lat": [40.0, 40.0],
            "long": [-90.0, -90.0],
            "merch_lat": [40.0, 41.0],
            "merch_long": [-90.0, -90.0],
            "category": ["shopping_net", "grocery_pos"],
            "first": ["Jane", "John"],
            "last": ["Doe", "Roe"],
            "street": ["1 Main St", "2 Oak Ave"],
            "cc_num": ["4000", "4001"],
            "dob": ["1985-04-12", "1990-01-01"],
            "trans_num": ["tx1", "tx2"],
        }
    )


def test_only_allowed_columns_come_out():
    features = build_features(make_rows())
    assert list(features.columns) == FEATURES
    assert not set(PERSONAL) & set(features.columns)


def test_time_features():
    features = build_features(make_rows())
    assert features["hour"].tolist() == [23, 12]
    assert features["is_night"].tolist() == [1, 0]
    assert features["day_of_week"].tolist() == [0, 5]  # Monday, Saturday


def test_amount_is_log_scaled():
    assert build_features(make_rows())["log_amt"].iloc[0] == 0.0  # log1p(0) = 0


def test_distance():
    assert haversine_km(40.0, -90.0, 40.0, -90.0) == 0.0
    assert haversine_km(40.0, -90.0, 41.0, -90.0) == pytest.approx(111.2, abs=0.5)  # 1 degree
