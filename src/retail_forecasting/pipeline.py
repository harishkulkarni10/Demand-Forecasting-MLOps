from __future__ import annotations

import json
from pathlib import Path

import mlflow
import pandas as pd

from retail_forecasting.config import Settings
from retail_forecasting.data.transformation import build_feature_table, load_features
from retail_forecasting.data.validation import validate_raw_data
from retail_forecasting.evaluation import metrics
from retail_forecasting.inventory import make_replenishment_plan
from retail_forecasting.models import ForecastModel, fit_global_model, save_model


def _day_number(frame: pd.DataFrame) -> pd.Series:
    return frame["d"].str.removeprefix("d_").astype(int)


def recursive_forecast(
    model: ForecastModel, future: pd.DataFrame, history: pd.DataFrame, settings: Settings
) -> pd.Series:
    """Forecast a horizon without exposing any target values inside that horizon.

    Calendar and price columns are known exogenous inputs. Lag and rolling features are rebuilt
    from observed history, then from prior predictions as the horizon advances.
    """
    values = history.sort_values("date").groupby("series_id", observed=True)["sales"].agg(list).to_dict()
    output: list[pd.Series] = []
    for _, day_frame in future.sort_values("date").groupby("date", sort=True):
        step = day_frame.copy()
        for lag in settings.features.lags:
            step[f"lag_{lag}"] = [series[-lag] if len(series) >= lag else 0.0 for series in (values.get(key, []) for key in step["series_id"])]
        for window in settings.features.rolling_windows:
            histories = [values.get(key, [])[-window:] for key in step["series_id"]]
            step[f"rolling_mean_{window}"] = [float(pd.Series(series).mean()) if series else 0.0 for series in histories]
            step[f"rolling_std_{window}"] = [float(pd.Series(series).std()) if len(series) > 1 else 0.0 for series in histories]
        prediction = model.predict(step)
        output.append(prediction)
        for series_id, value in zip(step["series_id"], prediction, strict=True):
            values.setdefault(series_id, []).append(float(value))
    return pd.concat(output).sort_index()


def train_and_backtest(settings: Settings) -> tuple[ForecastModel, dict[str, float]]:
    frame = load_features(settings)
    days = _day_number(frame)
    cutoff = settings.data.train_end_day
    train = frame[(days <= cutoff) & (days > settings.features.min_history_days)].copy()
    valid = frame[(days > cutoff) & (days <= cutoff + settings.data.validation_days)].copy()
    if valid.empty:
        raise ValueError("Validation window exceeds available labels. Choose an earlier train_end_day.")
    model = fit_global_model(train, settings)
    valid["prediction"] = recursive_forecast(model, valid, train, settings)
    benchmark = valid["lag_7"].fillna(valid["lag_1"]).fillna(0)
    result = {f"candidate_{key}": value for key, value in metrics(valid["sales"], valid["prediction"]).items()}
    result.update({f"baseline_{key}": value for key, value in metrics(valid["sales"], benchmark).items()})
    result["wape_improvement"] = result["baseline_wape"] - result["candidate_wape"]
    result["promotion_approved"] = float(result["wape_improvement"] >= settings.evaluation.minimum_wape_improvement)
    settings.paths.artifact_dir.mkdir(parents=True, exist_ok=True)
    (settings.paths.artifact_dir / "validation_predictions.parquet").unlink(missing_ok=True)
    valid.to_parquet(settings.paths.artifact_dir / "validation_predictions.parquet", index=False)
    (settings.paths.artifact_dir / "train_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    tracking_uri = __import__("os").environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(settings.project["name"])
    with mlflow.start_run(run_name="global-lightgbm-backtest"):
        mlflow.log_params(settings.model.params)
        mlflow.log_metrics(result)
        mlflow.log_artifact(str(settings.paths.artifact_dir / "train_metrics.json"))
    if not bool(result["promotion_approved"]):
        raise RuntimeError(f"Candidate rejected by champion gate: {result}")
    save_model(model, settings.paths.model_dir)
    return model, result


def batch_score(settings: Settings, model: ForecastModel) -> pd.DataFrame:
    frame = load_features(settings)
    days = _day_number(frame)
    start = settings.data.train_end_day + settings.data.validation_days + 1
    scoring = frame[(days >= start) & (days < start + settings.data.forecast_horizon)].copy()
    if scoring.empty:
        raise ValueError("No scoring rows available in M5 history")
    history = frame[days < start]
    scoring["prediction"] = recursive_forecast(model, scoring, history, settings)
    output = settings.paths.artifact_dir / "forecasts.parquet"
    scoring[["series_id", "date", "prediction", "item_id", "store_id"]].to_parquet(output, index=False)
    return scoring


def run_all(settings: Settings) -> dict[str, float]:
    validate_raw_data(settings.paths.raw_dir)
    build_feature_table(settings)
    model, result = train_and_backtest(settings)
    forecasts = batch_score(settings, model)
    plan = make_replenishment_plan(forecasts[["series_id", "date", "prediction"]], settings.inventory)
    plan.to_parquet(settings.paths.artifact_dir / "inventory_plan.parquet", index=False)
    return result
