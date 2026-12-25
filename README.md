# Retail Demand Forecasting & Inventory Intelligence

**Production-ready MLOps system for 28-day SKU x store demand forecasting and inventory planning.**

Built on the public M5 retail dataset from Zenodo, this project demonstrates a complete machine learning pipeline from raw data to deployed serving and inventory recommendations.

---

## Overview

This MLOps project covers the full lifecycle of a demand forecasting system:

- Data Ingestion: Download and validate the M5 retail dataset from Zenodo
- Schema Validation: Enforce column structure and data integrity
- Feature Engineering: Create lag, rolling window, calendar, and price features
- Model Training: LightGBM global regressor with backtesting and WAPE-based champion gating
- Model Evaluation: Segment metrics, baseline comparison, quality gates
- Inventory Planning: Convert forecasts to replenishment recommendations with safety stock
- Experiment Tracking: MLflow integration with SQLite backend
- Pipeline Orchestration: DVC-managed stages (features -> train -> score)
- Serving: FastAPI endpoint for real-time predictions
- Monitoring: Data quality summaries and drift detection
- CI/CD: GitHub Actions for testing and weekly scheduled retraining

---

## Architecture

```text
raw M5 CSVs      ->  validation      ->  long-form feature table
    |                  |
    └----->  feature engineering  ->  LightGBM global regressor
                                       |
                                       -> MLflow experiment tracking
                                       -> Backtesting & WAPE gate
                                       -> Champion model (champion.joblib)
                                       -> Batch forecasts & inventory plan
```

See `docs/architecture.md` for detailed diagrams and data flow descriptions.

---

## Quick Start

### 1. Bootstrap the environment

```powershell
# Create virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -e ".[dev]"
```

### 2. Download and validate data

```powershell
retail-forecast download-data
retail-forecast validate-data --config configs/base.yaml
```

### 3. Build features and train model

```powershell
retail-forecast build-features --config configs/base.yaml
retail-forecast train --config configs/base.yaml
```

### 4. Run the full pipeline

```powershell
retail-forecast run-pipeline --config configs/base.yaml
```

This executes: validate -> build-features -> train -> evaluate -> batch-score -> inventory-plan

### 5. Start the serving API

```powershell
# Using docker-compose (recommended)
docker compose up --build

# Or run directly with uvicorn
uvicorn retail_forecasting.serving.api:app --host 0.0.0.0 --port 8000
```

Health check: `curl http://localhost:8000/health`

### 6. Launch MLflow UI

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

---

## Available Commands

| Command | Description |
| ------- | ----------- |
| `retail-forecast download-data` | Download M5 dataset from Zenodo |
| `retail-forecast validate-data` | Validate raw data integrity |
| `retail-forecast build-features` | Build feature table from raw data |
| `retail-forecast train` | Train and backtest LightGBM model |
| `retail-forecast evaluate` | Evaluate model performance |
| `retail-forecast batch-score` | Generate batch forecasts |
| `retail-forecast inventory-plan` | Generate inventory recommendations |
| `retail-forecast run-pipeline` | Execute full end-to-end pipeline |
| `retail-forecast quality-summary` | Show data quality metrics |

---

## Project Structure

```
demand-forecasting-mlops/
 .github/                # GitHub Actions workflows (CI + weekly retraining)
 configs/                # YAML configuration (base.yaml)
   └── base.yaml         # LightGBM, features, evaluation, inventory config
 data/                   # Raw (zenodo) and processed data
   ├── raw/              # M5 CSVs (calendar.csv, sell_prices.csv, sales_train_validation.csv)
   └── processed/        # features.parquet (generated)
 docs/                   # Architecture documentation
 models/                 # Trained model artifacts (champion.joblib)
 notebooks/              # Jupyter notebooks (audit, feature engineering, experiments, evaluation, inventory)
 scripts/                # Monitoring scripts (drift report generator)
 src/                    # Python package (retail_forecasting)
   ├── __init__.py       # Package init + __version__
   ├── config.py         # Pydantic Settings configuration loader
   ├── cli.py            # Typer CLI commands
   ├── data/             # Data ingestion, transformation, validation, schemas
   ├── evaluation.py     # WAPE, MAE, RMSE, bias, segment metrics
   ├── inventory.py      # Reorder point, safety stock, replenishment planning
   ├── models.py         # LightGBM ForecastModel, fit_global_model, save/load
   ├── monitoring.py     # Data quality summary, drift report
   ├── pipeline.py       # recursive_forecast, train_and_backtest, batch_score, run_all
   ├── serving/          # FastAPI serving API
   │   ├── __init__.py
   │   └── api.py
   └── tests/            # (test_*.py - quality gates)
 .env.example            # Environment variables template
 .gitignore              # Git exclusions
 COMMANDS.md             # Local development commands reference
 Dockerfile              # Container definition
 docker-compose.yml      # Local services (FastAPI + MLflow)
 dvc.yaml                # Pipeline stages (features -> train -> score)
 pyproject.toml          # Project metadata & dependencies
 mlflow.db               # SQLite experiment tracking backend
 README.md               # You are here
```

---

## Configuration

Edit `configs/base.yaml` to customize:

| Section | Key Parameters |
| ------- | ------------- |
| **project** | `name`, `seed` |
| **data** | `max_series` (limit SKUs), `train_end_day`, `validation_days`, `forecast_horizon` |
| **features** | `lags` `[1, 7, 14, 28]`, `rolling_windows` `[7, 28]`, `min_history_days` |
| **model** | `type` (lightgbm), `objective`, `learning_rate`, `n_estimators`, `num_leaves` |
| **evaluation** | `minimum_wape_improvement` (champion gate threshold) |
| **inventory** | `service_level` (0.95), `lead_time_days`, `review_period_days`, `holding_cost_rate` |

---

## Testing

Run the full test suite:

```powershell
pytest -q --cov=retail_forecasting --cov-report=term-missing
```

Individual test files:
- `tests/test_config.py` - Configuration validation
- `tests/test_evaluation.py` - Metric calculations
- `tests/test_inventory.py` - Reorder point logic

---

## Deployment

### Docker

Build and run via docker-compose:

```powershell
docker compose up --build
```

This starts:
- **api**: FastAPI service on port 8000
- **mlflow**: MLflow tracking server on port 5000

### Manual Deployment

1. Train model and champion it: `retail-forecast run-pipeline`
2. Deploy the `models/champion.joblib` artifact
3. Run the FastAPI service with the model loaded
4. Configure MLflow tracking URI for experiment tracking

---

## Data Dictionary

### M5 Dataset Files (downloaded from Zenodo)

| File | Description |
| ---- | ----------- |
| `sales_train_validation.csv` | Historical daily sales per SKU-store (columns d_1 through d_1913) |
| `calendar.csv` | Date metadata (events, wday, month, year, snap indicators) |
| `sell_prices.csv` | Walmart pricing per store-item-week |

### Feature Columns (generated)

- **Lags**: `lag_1`, `lag_7`, `lag_14`, `lag_28` (past sales values)
- **Rolling windows**: `rolling_mean_7`, `rolling_mean_28`, `rolling_std_7`, `rolling_std_28`
- **Calendar**: `wday`, `month`, `year`, `is_event`, `snap_eligible`
- **Price**: `sell_price`, `price_change_pct`

### Target

- `sales`: Daily unit sales (continuous, non-negative)

---

## Authors

Harish Kulkarni - *Initial work*

See the [GitHub repository](https://github.com/harishkulkarni10/Demand-Forecasting-MLOps) for full contribution history.

---

## License

This project is licensed under the MIT License - see the repository for details.

---

## Acknowledgments

- M5 Competition dataset (available on Zenodo: [10.5281/zenodo.10203108](https://zenodo.org/records/10203108))
- LightGBM, scikit-learn, pandas, PyYAML, pydantic-evltra teams
- MLflow and DVC communities for MLOps tooling
- Evidently AI for monitoring inspiration