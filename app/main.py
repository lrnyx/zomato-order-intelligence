"""FastAPI service for the Zomato Order Intelligence models and support assistant.

Model artifacts are loaded once in the lifespan context. Requests reuse the same
saved pipelines and build_features step that were used during training.
"""
from contextlib import asynccontextmanager
import json
from pathlib import Path
import time
from typing import Literal

from fastapi import FastAPI, Request
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sklearn.metrics import r2_score

from mlops.monitoring import PredictionMonitor
from src.features import CAT, NUM

ROOT = Path(__file__).resolve().parents[1]
ETA_MODEL_PATH = ROOT / "models/eta_pipeline.joblib"
CANCEL_MODEL_PATH = ROOT / "models/cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models/cancel_threshold.json"
CONFIG_PATH = ROOT / "config/support.json"

ETA_VERSION = "eta-lasso-alpha-0.01-v1"
CANCEL_VERSION = "cancel-logistic-threshold-0.10-v1"
SUPPORT_VERSION = "support-qwen2.5-0.5b-extractive-v1"

RAW_INPUTS = [
    "restaurant_id", "order_ts", "city", "items", "order_value_inr",
    "distance_km", "prep_time_min", "rider_load", "weather",
    "payment_mode", "promo_used",
]

MONITOR = PredictionMonitor()


class OrderInput(BaseModel):
    """Validated order-time inputs accepted by both Part B prediction endpoints."""

    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    restaurant_id: int = Field(ge=1)
    order_ts: str = Field(min_length=1)
    city: str = Field(min_length=1)
    items: int = Field(ge=1)
    order_value_inr: float = Field(ge=0)
    distance_km: float = Field(ge=0)
    prep_time_min: float = Field(ge=0)
    rider_load: float = Field(ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: str = Field(min_length=1)
    promo_used: Literal[0, 1]

    @field_validator("order_ts")
    @classmethod
    def parseable_timestamp(cls, value):
        parsed = pd.to_datetime(value, errors="coerce")
        if pd.isna(parsed):
            raise ValueError("order_ts must be a parseable timestamp")
        return value


class SupportQuery(BaseModel):
    """Question for the local support assistant."""

    question: str


def warm_support():
    """Load Part D components once when local assets are present."""
    try:
        from app.local import language_model
        from app.retrieval import CROSS, ENCODER, collection, load
        language_model()
        load(ENCODER)
        load(CROSS)
        collection()
        return True
    except Exception:
        # The container can run without the gitignored index and model downloads.
        return False


@asynccontextmanager
async def lifespan(app):
    app.state.eta_pipeline = joblib.load(ETA_MODEL_PATH)
    app.state.cancel_pipeline = joblib.load(CANCEL_MODEL_PATH)
    app.state.threshold = float(json.loads(THRESHOLD_PATH.read_text())["threshold"])
    # Model-level ETA confidence: test R2 computed from the saved pipeline.
    try:
        test = pd.read_csv(ROOT / "data/test.csv")
        predictions = np.asarray(app.state.eta_pipeline.predict(test), dtype=float)
        app.state.eta_confidence = float(r2_score(test["delivery_time_min"], predictions))
    except Exception:
        app.state.eta_confidence = 0.0
    app.state.support_ready = warm_support()
    yield


app = FastAPI(title="Zomato Order Intelligence API", version="1.0.0", lifespan=lifespan)


def order_frame(payload: OrderInput):
    return pd.DataFrame([payload.model_dump()])


@app.get("/")
def root():
    return {
        "message": "Zomato Order Intelligence API",
        "endpoints": ["/health", "/info", "/predict/eta", "/predict/cancel-risk", "/support/ask"],
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info(request: Request):
    config = json.loads(CONFIG_PATH.read_text())
    return {
        "models": {
            "eta": {
                "name": "Lasso regression",
                "version": ETA_VERSION,
                "artifact": "models/eta_pipeline.joblib",
            },
            "cancel_risk": {
                "name": "Logistic regression",
                "version": CANCEL_VERSION,
                "artifact": "models/cancel_pipeline.joblib",
                "threshold": request.app.state.threshold,
            },
            "support": {
                "name": "Qwen2.5-0.5B-Instruct extractive retrieval assistant",
                "version": SUPPORT_VERSION,
                "retriever": config["retriever"],
                "similarity_threshold": config["threshold"],
            },
        },
        "feature_lists": {
            "raw_inputs": RAW_INPUTS,
            "numeric_model_features": NUM,
            "categorical_model_features": CAT,
        },
    }


@app.post("/predict/eta")
def predict_eta(payload: OrderInput, request: Request):
    start = time.perf_counter()
    try:
        rows = order_frame(payload)
        prediction = float(request.app.state.eta_pipeline.predict(rows)[0])
    except Exception:
        latency = (time.perf_counter() - start) * 1000
        MONITOR.record("/predict/eta", ETA_VERSION, None, None, latency, error=True)
        raise
    latency = (time.perf_counter() - start) * 1000
    MONITOR.record(
        "/predict/eta", ETA_VERSION, prediction, request.app.state.eta_confidence, latency
    )
    return {"eta_minutes": prediction, "model_version": ETA_VERSION}


@app.post("/predict/cancel-risk")
def predict_cancel_risk(payload: OrderInput, request: Request):
    start = time.perf_counter()
    try:
        rows = order_frame(payload)
        probability = float(request.app.state.cancel_pipeline.predict_proba(rows)[0, 1])
    except Exception:
        latency = (time.perf_counter() - start) * 1000
        MONITOR.record("/predict/cancel-risk", CANCEL_VERSION, None, None, latency, error=True)
        raise
    latency = (time.perf_counter() - start) * 1000
    threshold = request.app.state.threshold
    flag = int(probability >= threshold)
    confidence = max(probability, 1 - probability)
    MONITOR.record(
        "/predict/cancel-risk", CANCEL_VERSION, probability, confidence, latency, flag=flag
    )
    return {
        "cancel_probability": probability,
        "flag": flag,
        "threshold": threshold,
        "model_version": CANCEL_VERSION,
    }


@app.post("/support/ask")
def support_ask(payload: SupportQuery):
    from app.support import answer
    return answer(payload.question)
