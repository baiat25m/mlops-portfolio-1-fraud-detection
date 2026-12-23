"""Saves every prediction in Postgres: an audit trail of what the model decided, and why.

Each row keeps the full request, so later weeks can replay it (debugging), compare it with
training data (drift, week 23) and join it with labels when they arrive (real performance).
"""

import psycopg
from psycopg.types.json import Jsonb

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id          BIGSERIAL PRIMARY KEY,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    trans_num   TEXT NOT NULL,
    amt         DOUBLE PRECISION NOT NULL,
    category    TEXT NOT NULL,
    fraud_proba DOUBLE PRECISION NOT NULL,
    is_flagged  BOOLEAN NOT NULL,
    model_name  TEXT NOT NULL,
    threshold   DOUBLE PRECISION NOT NULL,
    request     JSONB NOT NULL
)
"""

INSERT = """
INSERT INTO predictions
    (trans_num, amt, category, fraud_proba, is_flagged, model_name, threshold, request)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
"""


class PredictionStore:
    def __init__(self, url: str):
        self.url = url

    def init_schema(self) -> None:
        with psycopg.connect(self.url) as conn:
            conn.execute(SCHEMA)

    def save(self, request: dict, fraud_proba: float, is_flagged: bool, metadata: dict) -> None:
        values = (
            request["trans_num"],
            request["amt"],
            request["category"],
            fraud_proba,
            is_flagged,
            metadata["model_name"],
            metadata["threshold"],
            Jsonb(request),
        )
        with psycopg.connect(self.url) as conn:  # commits when the block ends
            conn.execute(INSERT, values)

    def count(self) -> int:
        with psycopg.connect(self.url) as conn:
            return conn.execute("SELECT count(*) FROM predictions").fetchone()[0]
