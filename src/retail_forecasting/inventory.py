from __future__ import annotations

from statistics import NormalDist

import pandas as pd

from retail_forecasting.config import InventoryConfig


def make_replenishment_plan(
    forecasts: pd.DataFrame, inventory: InventoryConfig, on_hand: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Convert daily forecasts to transparent periodic-review reorder recommendations."""
    required = {"series_id", "date", "prediction"}
    if missing := required - set(forecasts.columns):
        raise ValueError(f"Forecasts missing columns: {sorted(missing)}")
    lead = forecasts.sort_values("date").groupby("series_id").head(inventory.lead_time_days)
    period = forecasts.sort_values("date").groupby("series_id").head(inventory.lead_time_days + inventory.review_period_days)
    lead_stats = lead.groupby("series_id")["prediction"].agg(["sum", "std"]).rename(columns={"sum": "lead_time_demand", "std": "daily_std"})
    cycle_demand = period.groupby("series_id")["prediction"].sum().rename("protection_demand")
    plan = lead_stats.join(cycle_demand).fillna(0)
    z_score = NormalDist().inv_cdf(inventory.service_level)
    plan["safety_stock"] = z_score * plan["daily_std"] * (inventory.lead_time_days**0.5)
    plan["reorder_point"] = plan["lead_time_demand"] + plan["safety_stock"]
    plan["target_stock"] = plan["protection_demand"] + plan["safety_stock"]
    if on_hand is None:
        plan["on_hand"] = 0.0
    else:
        plan = plan.join(on_hand.set_index("series_id")["on_hand"], how="left")
        plan["on_hand"] = plan["on_hand"].fillna(0.0)
    plan["recommended_order_qty"] = (plan["target_stock"] - plan["on_hand"]).clip(lower=0).round().astype(int)
    plan["reorder_now"] = plan["on_hand"] <= plan["reorder_point"]
    return plan.reset_index()
