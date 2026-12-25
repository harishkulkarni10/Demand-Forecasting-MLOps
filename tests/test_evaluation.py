import pandas as pd

from retail_forecasting.evaluation import metrics, wape


def test_wape_is_zero_for_perfect_forecast() -> None:
    actual = pd.Series([1, 2, 3])
    assert wape(actual, actual) == 0.0


def test_metrics_are_directionally_correct() -> None:
    result = metrics(pd.Series([10, 20]), pd.Series([12, 18]))
    assert result["mae"] == 2.0
    assert result["bias"] == 0.0
