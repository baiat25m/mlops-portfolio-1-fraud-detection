"""The fraud scoring API.

    uv run uvicorn fraud_detection.api.app:app --reload
    open http://127.0.0.1:8000/docs

GET  /health   is the process alive? (always 200 while it runs)
GET  /ready    is the model loaded? (200 ready, 503 not ready)
POST /predict  score one transaction

The model is loaded once at startup from MODEL_DIR (default models/latest), never per request.
"""

import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from fraud_detection.data import schema
from fraud_detection.model.features import build_features

logger = logging.getLogger("fraud_detection.api")


class Transaction(BaseModel):
    """One card transaction, exactly the fields the features need. Anything else is refused."""

    model_config = ConfigDict(extra="forbid")

    trans_num: str = Field(min_length=1)
    trans_date_trans_time: datetime
    amt: float = Field(gt=0, le=50_000)
    category: str
    city_pop: int = Field(ge=1)
    lat: float = Field(ge=-90, le=90)
    long: float = Field(ge=-180, le=180)
    merch_lat: float = Field(ge=-90, le=90)
    merch_long: float = Field(ge=-180, le=180)

    @field_validator("category")
    @classmethod
    def known_category(cls, value: str) -> str:
        if value not in schema.CATEGORIES:
            raise ValueError(f"unknown category; allowed: {', '.join(sorted(schema.CATEGORIES))}")
        return value


class Prediction(BaseModel):
    trans_num: str
    fraud_proba: float
    is_flagged: bool
    model_name: str
    threshold: float


def load_artifact(model_dir: Path) -> tuple[object, dict]:
    pipeline = joblib.load(model_dir / "model.joblib")
    metadata = json.loads((model_dir / "metadata.json").read_text())
    return pipeline, metadata


def create_app(model_dir: Path | None = None) -> FastAPI:
    model_dir = model_dir or Path(os.getenv("MODEL_DIR", "models/latest"))
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            state["pipeline"], state["metadata"] = load_artifact(model_dir)
            logger.info("model loaded: %s from %s", state["metadata"]["model_name"], model_dir)
        except Exception as exc:  # the service still starts, so /health works and /ready says why
            state["error"] = f"model not loaded from {model_dir}: {exc}"
            logger.error(state["error"])
        yield

    app = FastAPI(title="Fraud detection", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        if "pipeline" not in state:
            return JSONResponse(
                status_code=503, content={"status": "not ready", "reason": state.get("error")}
            )
        return {"status": "ready", "model": state["metadata"]["model_name"]}

    @app.post("/predict", response_model=Prediction)
    def predict(transaction: Transaction) -> Prediction:
        if "pipeline" not in state:
            raise HTTPException(status_code=503, detail="model not loaded")
        metadata = state["metadata"]
        row = pd.DataFrame([transaction.model_dump()])
        features = build_features(row)[metadata["features"]]
        proba = float(state["pipeline"].predict_proba(features)[0, 1])
        result = Prediction(
            trans_num=transaction.trans_num,
            fraud_proba=round(proba, 4),
            is_flagged=proba >= metadata["threshold"],
            model_name=metadata["model_name"],
            threshold=metadata["threshold"],
        )
        logger.info(
            "predict trans_num=%s amt=%.2f category=%s proba=%.4f flagged=%s model=%s",
            result.trans_num,
            transaction.amt,
            transaction.category,
            result.fraud_proba,
            result.is_flagged,
            result.model_name,
        )
        return result

    return app


logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s - %(message)s"
)
app = create_app()
