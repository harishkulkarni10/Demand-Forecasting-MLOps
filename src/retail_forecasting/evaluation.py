from __future__ import annotations

import numpy as np
import pandas as pd


def wape(actual: pd.Series, predicted: pd.Series) -> float:
    denominator = actual.abs().sum()
    return float((actual - predicted).abs().sum() / denominator) if denominator else 0.0


def metrics(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    error = predicted - actual
    return {
        "mae": float(error.abs().mean()),
        "wape": wape(actual, predicted),
        "bias": float(error.mean()),
        "rmse": float(np.sqrt((error**2).mean())),
    }


def segment_metrics(frame: pd.DataFrame, group: str = "cat_id") -> pd.DataFrame:
    return frame.groupby(group, observed=True).apply(
        lambda x: pd.Series(metrics(x["sales"], x["prediction"])), include_groups=False
    ).reset_index()
