"""Turn clean transactions into model features.

Two rules:
1. Only facts known AT the moment of the transaction. Nothing from the future.
2. No personal data. This is an allow-list: only the columns built here reach the model,
   so names, street, card number and birth date can never leak in by accident.
"""

import numpy as np
import pandas as pd

from fraud_detection.data import schema

NUMERIC_FEATURES = ["log_amt", "log_city_pop", "hour", "day_of_week", "is_night", "distance_km"]
CATEGORICAL_FEATURES = ["category"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

NIGHT_STARTS, NIGHT_ENDS = 22, 4  # 22:00 to 03:59
EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    """Distance in km between two points on Earth (works on whole columns at once)."""
    lat1, lon1, lat2, lon2 = (np.radians(v) for v in (lat1, lon1, lat2, lon2))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    ts = df[schema.TIMESTAMP_COLUMN]
    hour = ts.dt.hour
    features = pd.DataFrame(index=df.index)
    features["log_amt"] = np.log1p(df["amt"])
    features["log_city_pop"] = np.log1p(df["city_pop"])
    features["hour"] = hour
    features["day_of_week"] = ts.dt.day_of_week
    features["is_night"] = ((hour >= NIGHT_STARTS) | (hour < NIGHT_ENDS)).astype(int)
    features["distance_km"] = haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])
    features["category"] = df["category"]
    return features
