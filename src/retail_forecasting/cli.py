from __future__ import annotations

import json
from pathlib import Path

import typer

from retail_forecasting.config import load_config
from retail_forecasting.data.ingestion import download_m5
from retail_forecasting.data.transformation import build_feature_table, load_features
from retail_forecasting.data.validation import validate_raw_data
from retail_forecasting.inventory import make_replenishment_plan
from retail_forecasting.models import load_model
from retail_forecasting.pipeline import batch_score, run_all, train_and_backtest

app = typer.Typer(help="Demand forecasting and inventory planning commands.")


def settings(config: Path):
    return load_config(config)


@app.command("download-data")
def download_data(config: Path = typer.Option(Path("configs/base.yaml"))) -> None:
    destination = settings(config).paths.raw_dir
    download_m5(destination)
    typer.echo(f"M5 source data ready: {destination}")


@app.command("validate-data")
def validate_data(config: Path = typer.Option(Path("configs/base.yaml"))) -> None:
    typer.echo(json.dumps(validate_raw_data(settings(config).paths.raw_dir), indent=2))


@app.command("build-features")
def build_features(config: Path = typer.Option(Path("configs/base.yaml"))) -> None:
    frame = build_feature_table(settings(config))
    typer.echo(f"Wrote {len(frame):,} feature rows")


@app.command("train")
@app.command("evaluate")
def train(config: Path = typer.Option(Path("configs/base.yaml"))) -> None:
    _, results = train_and_backtest(settings(config))
    typer.echo(json.dumps(results, indent=2))


@app.command("batch-score")
def score(config: Path = typer.Option(Path("configs/base.yaml"))) -> None:
    config_object = settings(config)
    output = batch_score(config_object, load_model(config_object.paths.model_dir / "champion.joblib"))
    typer.echo(f"Wrote {len(output):,} forecasts")


@app.command("inventory-plan")
def inventory_plan(config: Path = typer.Option(Path("configs/base.yaml"))) -> None:
    config_object = settings(config)
    forecasts = __import__("pandas").read_parquet(config_object.paths.artifact_dir / "forecasts.parquet")
    plan = make_replenishment_plan(forecasts, config_object.inventory)
    plan.to_parquet(config_object.paths.artifact_dir / "inventory_plan.parquet", index=False)
    typer.echo(f"Wrote {len(plan):,} reorder recommendations")


@app.command("run-pipeline")
def run_pipeline(config: Path = typer.Option(Path("configs/base.yaml"))) -> None:
    results = run_all(settings(config))
    typer.echo(json.dumps(results, indent=2))


@app.command("quality-summary")
def quality_summary(config: Path = typer.Option(Path("configs/base.yaml"))) -> None:
    from retail_forecasting.monitoring import data_quality_summary

    typer.echo(json.dumps(data_quality_summary(load_features(settings(config))), indent=2))


if __name__ == "__main__":
    app()
