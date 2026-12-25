from __future__ import annotations

from pathlib import Path

import pandas as pd


def data_quality_summary(frame: pd.DataFrame) -> dict[str, float | int]:
    return {
        "rows": len(frame),
        "series": frame["series_id"].nunique(),
        "missing_rate": float(frame.isna().mean().mean()),
        "zero_sales_rate": float((frame["sales"] == 0).mean()),
    }


def write_drift_report(reference: pd.DataFrame, current: pd.DataFrame, output: Path) -> Path:
    """Dependency-light monitoring report; replace with Evidently dashboard in managed deployments."""
    numeric = reference.select_dtypes("number").columns.intersection(current.select_dtypes("number").columns)
    shift = pd.DataFrame({
        "feature": numeric,
        "reference_mean": [reference[c].mean() for c in numeric],
        "current_mean": [current[c].mean() for c in numeric],
    })
    shift["relative_mean_shift"] = (shift["current_mean"] - shift["reference_mean"]).abs() / shift["reference_mean"].abs().clip(lower=1e-6)
    output.parent.mkdir(parents=True, exist_ok=True)
    shift.to_html(output, index=False)
    return output
