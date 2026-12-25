from __future__ import annotations

from pathlib import Path

import pandas as pd

from retail_forecasting.data.schemas import CalendarSchema, PricesSchema, validate_required_columns


def validate_raw_data(raw_dir: Path) -> dict[str, int]:
    calendar_path = raw_dir / "calendar.csv"
    prices_path = raw_dir / "sell_prices.csv"
    sales_path = raw_dir / "sales_train_validation.csv"
    for path in (calendar_path, prices_path, sales_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing raw source: {path}")
    calendar = CalendarSchema.validate(pd.read_csv(calendar_path))
    prices = PricesSchema.validate(pd.read_csv(prices_path))
    sales_head = pd.read_csv(sales_path, nrows=5)
    id_columns = {"id", "item_id", "dept_id", "cat_id", "store_id", "state_id"}
    validate_required_columns(set(sales_head.columns), id_columns, "sales_train_validation.csv")
    day_columns = [column for column in sales_head.columns if column.startswith("d_")]
    if not day_columns:
        raise ValueError("Sales data contains no d_<day> targets")
    if prices.duplicated(["store_id", "item_id", "wm_yr_wk"]).any():
        raise ValueError("Price data has duplicate store/item/week keys")
    return {"calendar_rows": len(calendar), "price_rows": len(prices), "sales_day_columns": len(day_columns)}
