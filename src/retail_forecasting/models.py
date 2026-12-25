from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd

from retail_forecasting.config import Settings

NON_FEATURES = {"sales", "date", "d", "id", "series_id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "wm_yr_wk"}


@dataclass
class ForecastModel:
    estimator: lgb.LGBMRegressor
    features: list[str]
    metadata: dict[str, str | int | float]

    def predict(self, frame: pd.DataFrame) -> pd.Series:
        return pd.Series(self.estimator.predict(frame[self.features]), index=frame.index).clip(lower=0)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    columns = [column for column in frame.columns if column not in NON_FEATURES]
    return [column for column in columns if pd.api.types.is_numeric_dtype(frame[column])]


def fit_global_model(train: pd.DataFrame, settings: Settings) -> ForecastModel:
    features = feature_columns(train)
    valid = train.dropna(subset=features + ["sales"])
    estimator = lgb.LGBMRegressor(**settings.model.params, verbosity=-1)
    estimator.fit(valid[features], valid["sales"])
    return ForecastModel(estimator=estimator, features=features, metadata={"model_type": "LightGBM global regressor"})


def save_model(model: ForecastModel, model_dir: Path) -> Path:
    path = model_dir / "champion.joblib"
    joblib.dump(model, path)
    return path


def load_model(path: Path) -> ForecastModel:
    return joblib.load(path)
