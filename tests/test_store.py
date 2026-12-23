"""Prediction logging against a real Postgres. Skipped unless TEST_DATABASE_URL is set:

docker compose up -d db
export TEST_DATABASE_URL=postgresql://fraud:<password>@localhost:5432/fraud
uv run pytest tests/test_store.py
"""

import os

import psycopg
import pytest

from fraud_detection.api.store import PredictionStore

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="set TEST_DATABASE_URL to run Postgres tests")

REQUEST = {
    "trans_num": "tx-store-1",
    "trans_date_trans_time": "2020-06-21T02:13:00",
    "amt": 940.5,
    "category": "shopping_net",
    "city_pop": 3000,
    "lat": 40.0,
    "long": -90.0,
    "merch_lat": 40.3,
    "merch_long": -90.2,
}
METADATA = {"model_name": "lightgbm", "threshold": 0.013}


@pytest.fixture
def store():
    store = PredictionStore(URL)
    store.init_schema()
    with psycopg.connect(URL) as conn:
        conn.execute("TRUNCATE predictions")
    return store


def test_init_schema_can_run_twice(store):
    store.init_schema()  # CREATE TABLE IF NOT EXISTS: safe on every startup


def test_save_and_count(store):
    assert store.count() == 0
    store.save(REQUEST, 0.51, True, METADATA)
    store.save({**REQUEST, "trans_num": "tx-store-2"}, 0.0002, False, METADATA)
    assert store.count() == 2


def test_full_request_is_kept(store):
    store.save(REQUEST, 0.51, True, METADATA)
    with psycopg.connect(URL) as conn:
        row = conn.execute(
            "SELECT trans_num, is_flagged, model_name, request FROM predictions"
        ).fetchone()
    assert row[:3] == ("tx-store-1", True, "lightgbm")
    assert row[3] == REQUEST  # JSONB comes back as a dict
