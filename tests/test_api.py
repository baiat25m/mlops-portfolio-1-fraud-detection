"""API tests: valid input, invalid input, missing fields, wrong types, model fails to load."""

import os
from pathlib import Path
from unittest.mock import MagicMock

import psycopg
import pytest
from fastapi.testclient import TestClient

from fraud_detection.api.app import create_app

VALID = {
    "trans_num": "tx-1",
    "trans_date_trans_time": "2020-06-21T02:13:00",
    "amt": 940.5,
    "category": "shopping_net",
    "city_pop": 3000,
    "lat": 40.0,
    "long": -90.0,
    "merch_lat": 40.3,
    "merch_long": -90.2,
}


@pytest.fixture
def client(trained_model_dir):
    with TestClient(create_app(Path(trained_model_dir))) as c:  # `with` runs the startup
        yield c


def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok"}
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"


def test_predict_valid(client):
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    body = response.json()
    assert body["trans_num"] == "tx-1"
    assert 0 <= body["fraud_proba"] <= 1
    assert isinstance(body["is_flagged"], bool)
    assert body["model_name"] in {"logreg", "lightgbm"}


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("amt", -5),  # must be > 0
        ("amt", 0),
        ("category", "crypto_exchange"),  # not a known category
        ("lat", 123.0),  # outside -90..90
        ("trans_num", ""),  # empty id
    ],
)
def test_invalid_values_rejected(client, field, bad_value):
    response = client.post("/predict", json={**VALID, field: bad_value})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][-1] == field


def test_missing_field_rejected(client):
    body = {k: v for k, v in VALID.items() if k != "amt"}
    response = client.post("/predict", json=body)
    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "missing"


@pytest.mark.parametrize(
    ("field", "wrong_type"),
    [("amt", "lots"), ("city_pop", "big"), ("trans_date_trans_time", "yesterday")],
)
def test_wrong_types_rejected(client, field, wrong_type):
    response = client.post("/predict", json={**VALID, field: wrong_type})
    assert response.status_code == 422


def test_unknown_field_rejected(client):
    # a client must never send the label (or anything else the model doesn't use)
    response = client.post("/predict", json={**VALID, "is_fraud": 1})
    assert response.status_code == 422


def test_model_fails_to_load(tmp_path):
    with TestClient(create_app(tmp_path / "no-model-here")) as client:
        assert client.get("/health").status_code == 200  # the process is alive...
        ready = client.get("/ready")
        assert ready.status_code == 503  # ...but not ready
        assert "no-model-here" in ready.json()["reason"]
        assert client.post("/predict", json=VALID).status_code == 503


def test_stats_disabled_without_database(client):
    response = client.get("/stats")
    assert response.status_code == 503
    assert client.get("/ready").json()["database"] == "disabled"


def test_database_down_does_not_stop_predictions(trained_model_dir):
    # nothing listens on port 1: the log fails, the prediction must still succeed
    app = create_app(Path(trained_model_dir), database_url="postgresql://x@localhost:1/x")
    with TestClient(app) as client:
        assert client.get("/ready").json()["database"].startswith("error")
        assert client.post("/predict", json=VALID).status_code == 200
        assert client.get("/stats").status_code == 503


def test_ready_reports_database_lost_after_startup(trained_model_dir, monkeypatch):
    connect = MagicMock()  # stands in for Postgres: works at startup, goes down later
    monkeypatch.setattr("fraud_detection.api.store.psycopg.connect", connect)
    app = create_app(Path(trained_model_dir), database_url="postgresql://x@db/x")
    with TestClient(app) as client:
        assert client.get("/ready").json()["database"] == "connected"
        connect.side_effect = psycopg.OperationalError("database is down")
        response = client.get("/ready")
        assert response.status_code == 200  # it can still score, so it stays ready
        assert response.json()["database"] == "error: database is down"


@pytest.mark.skipif(
    not os.environ.get("TEST_DATABASE_URL"), reason="set TEST_DATABASE_URL to run Postgres tests"
)
def test_predictions_are_logged(trained_model_dir):
    app = create_app(Path(trained_model_dir), database_url=os.environ["TEST_DATABASE_URL"])
    with TestClient(app) as client:
        assert client.get("/ready").json()["database"] == "connected"
        before = client.get("/stats").json()["predictions_logged"]
        client.post("/predict", json=VALID)
        client.post("/predict", json={**VALID, "amt": -1})  # rejected: must not be logged
        assert client.get("/stats").json()["predictions_logged"] == before + 1
