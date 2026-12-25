from pathlib import Path

import pandas as pd

from retail_forecasting.monitoring import write_drift_report

root = Path(__file__).resolve().parents[1]
features = pd.read_parquet(root / "data/processed/features.parquet")
cutoff = int(features["d"].str.split("_").str[-1].astype(int).quantile(0.8))
reference = features[features["d"].str.split("_").str[-1].astype(int) <= cutoff]
current = features[features["d"].str.split("_").str[-1].astype(int) > cutoff]
print(write_drift_report(reference, current, root / "artifacts/drift_report.html"))
