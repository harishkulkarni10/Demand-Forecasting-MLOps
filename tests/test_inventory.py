import pandas as pd

from retail_forecasting.config import InventoryConfig
from retail_forecasting.inventory import make_replenishment_plan


def test_low_inventory_generates_order() -> None:
    forecasts = pd.DataFrame({"series_id": ["a"] * 14, "date": pd.date_range("2024-01-01", periods=14), "prediction": [10.0] * 14})
    plan = make_replenishment_plan(forecasts, InventoryConfig(), pd.DataFrame({"series_id": ["a"], "on_hand": [0]}))
    assert plan.loc[0, "reorder_now"]
    assert plan.loc[0, "recommended_order_qty"] > 0
