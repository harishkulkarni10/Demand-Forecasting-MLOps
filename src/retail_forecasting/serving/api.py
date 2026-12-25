from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from retail_forecasting.inventory import make_replenishment_plan
from retail_forecasting.models import ForecastModel, load_model


class FeatureRequest(BaseModel):
    records: list[dict[str, Any]] = Field(min_length=1)


class InventoryRequest(BaseModel):
    forecasts: list[dict[str, Any]] = Field(min_length=1)
    on_hand: list[dict[str, Any]] | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.environ.get("MODEL_PATH", "models/champion.joblib"))
    app.state.model = load_model(model_path) if model_path.exists() else None
    yield


app = FastAPI(title="Retail Forecasting API", version="0.1.0", lifespan=lifespan)


def model_or_503() -> ForecastModel:
    model = app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="No promoted model found. Run the training pipeline first.")
    return model


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": "loaded" if getattr(app.state, "model", None) else "unavailable"}


@app.post("/v1/forecast")
def forecast(request: FeatureRequest) -> dict[str, list[float]]:
    frame = pd.DataFrame(request.records)
    model = model_or_503()
    missing = set(model.features) - set(frame.columns)
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing model features: {sorted(missing)}")
    return {"predictions": model.predict(frame).round(3).tolist()}


@app.post("/v1/inventory-plan")
def inventory_plan(request: InventoryRequest) -> list[dict[str, Any]]:
    forecasts = pd.DataFrame(request.forecasts)
    on_hand = pd.DataFrame(request.on_hand) if request.on_hand else None
    try:
        from retail_forecasting.config import InventoryConfig

        plan = make_replenishment_plan(forecasts, InventoryConfig(), on_hand)
    except (ValueError, KeyError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return plan.to_dict(orient="records")
