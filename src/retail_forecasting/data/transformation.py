from __future__ import annotations

from pathlib import Path

import pandas as pd

from retail_forecasting.config import Settings

ID_COLUMNS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


def build_feature_table(settings: Settings) -> pd.DataFrame:
    """Convert M5 wide sales safely into a causal SKU-store daily feature table."""
    raw = settings.paths.raw_dir
    sales = pd.read_csv(raw / "sales_train_validation.csv")
    if settings.data.max_series is not None:
        sales = sales.sort_values("id").head(settings.data.max_series)
    calendar = pd.read_csv(raw / "calendar.csv", parse_dates=["date"])
    prices = pd.read_csv(raw / "sell_prices.csv")
    day_cols = [column for column in sales.columns if column.startswith("d_")]
    long = sales[ID_COLUMNS + day_cols].melt(ID_COLUMNS, var_name="d", value_name="sales")
    long["series_id"] = long["item_id"] + "__" + long["store_id"]
    calendar_columns = ["d", "date", "wm_yr_wk", "wday", "month", "year", "event_name_1", "event_type_1", "snap_CA", "snap_TX", "snap_WI"]
    frame = long.merge(calendar[calendar_columns], on="d", how="left", validate="many_to_one")
    frame = frame.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left", validate="many_to_one")
    frame["sell_price"] = frame.groupby("series_id")["sell_price"].ffill().bfill().fillna(0.0)
    frame["price_change_pct"] = frame.groupby("series_id")["sell_price"].pct_change().replace([float("inf"), -float("inf")], 0).fillna(0)
    frame["is_event"] = frame["event_name_1"].notna().astype("int8")
    frame["snap_eligible"] = (
        ((frame["state_id"] == "CA") & (frame["snap_CA"] == 1))
        | ((frame["state_id"] == "TX") & (frame["snap_TX"] == 1))
        | ((frame["state_id"] == "WI") & (frame["snap_WI"] == 1))
    ).astype("int8")
    frame = frame.sort_values(["series_id", "date"])
    for lag in settings.features.lags:
        frame[f"lag_{lag}"] = frame.groupby("series_id")["sales"].shift(lag)
    for window in settings.features.rolling_windows:
        shifted = frame.groupby("series_id")["sales"].shift(1)
        frame[f"rolling_mean_{window}"] = shifted.groupby(frame["series_id"]).transform(lambda s: s.rolling(window).mean())
        frame[f"rolling_std_{window}"] = shifted.groupby(frame["series_id"]).transform(lambda s: s.rolling(window).std())
    frame = frame.drop(columns=["event_name_1", "event_type_1", "snap_CA", "snap_TX", "snap_WI"])
    output = settings.paths.processed_dir / "features.parquet"
    frame.to_parquet(output, index=False)
    return frame


def load_features(settings: Settings) -> pd.DataFrame:
    path = settings.paths.processed_dir / "features.parquet"
    if not path.exists():
        raise FileNotFoundError("Feature table missing; run build-features first.")
    return pd.read_parquet(path)
