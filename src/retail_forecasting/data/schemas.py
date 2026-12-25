from __future__ import annotations

import pandera.pandas as pa
from pandera.typing import Series


class CalendarSchema(pa.DataFrameModel):
    date: Series[str]
    wm_yr_wk: Series[int]
    d: Series[str]

    class Config:
        coerce = True


class PricesSchema(pa.DataFrameModel):
    store_id: Series[str]
    item_id: Series[str]
    wm_yr_wk: Series[int]
    sell_price: Series[float] = pa.Field(ge=0)

    class Config:
        coerce = True


def validate_required_columns(columns: set[str], required: set[str], name: str) -> None:
    missing = required - columns
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")
