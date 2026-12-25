from retail_forecasting.config import load_config


def test_config_loads_from_project_file() -> None:
    settings = load_config("configs/base.yaml")
    assert settings.data.forecast_horizon == 28
