from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class Paths(BaseModel):
    raw_dir: Path
    processed_dir: Path
    model_dir: Path
    artifact_dir: Path


class DataConfig(BaseModel):
    max_series: int | None = 500
    train_end_day: int = 1857
    validation_days: int = 28
    forecast_horizon: int = 28


class FeatureConfig(BaseModel):
    lags: list[int] = Field(default_factory=lambda: [1, 7, 14, 28])
    rolling_windows: list[int] = Field(default_factory=lambda: [7, 28])
    min_history_days: int = 56


class ModelConfig(BaseModel):
    type: str = "lightgbm"
    params: dict[str, Any] = Field(default_factory=dict)


class EvaluationConfig(BaseModel):
    minimum_wape_improvement: float = 0.01


class InventoryConfig(BaseModel):
    service_level: float = 0.95
    lead_time_days: int = 7
    review_period_days: int = 7
    holding_cost_rate: float = 0.20


class Settings(BaseModel):
    project: dict[str, Any]
    paths: Paths
    data: DataConfig
    features: FeatureConfig
    model: ModelConfig
    evaluation: EvaluationConfig
    inventory: InventoryConfig

    def ensure_directories(self) -> None:
        for path in self.paths.model_dump().values():
            path.mkdir(parents=True, exist_ok=True)


def load_config(path: str | Path) -> Settings:
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as file:
        raw = yaml.safe_load(file)
    settings = Settings.model_validate(raw)
    root = config_path.parent.parent
    for field in ("raw_dir", "processed_dir", "model_dir", "artifact_dir"):
        value = getattr(settings.paths, field)
        if not value.is_absolute():
            setattr(settings.paths, field, root / value)
    settings.ensure_directories()
    return settings
