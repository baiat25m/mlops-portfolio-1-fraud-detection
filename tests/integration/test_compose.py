"""Integration tests: real HTTP calls to the running Compose stack (API container + Postgres).

    docker compose up --build -d
    FRAUD_API_URL=http://localhost:8000 uv run pytest tests/integration -v

Skipped unless FRAUD_API_URL is set, so a plain `uv run pytest` stays fast and needs no Docker.
Uses only the standard library: these tests talk to the service the way a client would.
"""

import json
import os
import urllib.error
import urllib.request
import uuid

import pytest

BASE = os.environ.get("FRAUD_API_URL", "").rstrip("/")
pytestmark = pytest.mark.skipif(not BASE, reason="set FRAUD_API_URL to run against Compose")


def call(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        BASE + path, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:  # 4xx/5xx still carry a JSON body
        return error.code, json.loads(error.read())


def transaction(**changes) -> dict:
    body = {
        "trans_num": f"it-{uuid.uuid4().hex[:12]}",
        "trans_date_trans_time": "2020-06-21T02:13:00",
        "amt": 940.5,
        "category": "shopping_net",
        "city_pop": 3000,
        "lat": 40.0,
        "long": -90.0,
        "merch_lat": 40.3,
        "merch_long": -90.2,
    }
    return {**body, **changes}


def logged() -> int:
    status, body = call("GET", "/stats")
    assert status == 200, body
    return body["predictions_logged"]


def test_health():
    assert call("GET", "/health") == (200, {"status": "ok"})


def test_ready_with_model_and_database():
    status, body = call("GET", "/ready")
    assert status == 200, body
    assert body["model"] == "lightgbm"
    assert body["database"] == "connected"


def test_predict_returns_a_score():
    tx = transaction()
    status, body = call("POST", "/predict", tx)
    assert status == 200, body
    assert body["trans_num"] == tx["trans_num"]
    assert 0 <= body["fraud_proba"] <= 1
    assert body["is_flagged"] == (body["fraud_proba"] >= body["threshold"])


def test_every_prediction_is_logged():
    before = logged()
    for _ in range(3):
        assert call("POST", "/predict", transaction())[0] == 200
    assert logged() == before + 3


def test_rejected_request_is_not_logged():
    before = logged()
    status, _ = call("POST", "/predict", transaction(amt=-5))
    assert status == 422
    assert logged() == before
