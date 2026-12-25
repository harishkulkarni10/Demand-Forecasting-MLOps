# Local development, MLOps and deployment commands

## Bootstrap

```powershell
py -3.12 -m venv .venv  # Python 3.11 is also supported
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
copy .env.example .env
```

## Data and training

```powershell
# Downloads the public Zenodo M5 archive, verifies required files, and extracts only once.
retail-forecast download-data
retail-forecast validate-data --config configs/base.yaml
retail-forecast build-features --config configs/base.yaml
retail-forecast train --config configs/base.yaml
retail-forecast evaluate --config configs/base.yaml
retail-forecast batch-score --config configs/base.yaml
retail-forecast inventory-plan --config configs/base.yaml

# Or execute the reproducible end-to-end flow
retail-forecast run-pipeline --config configs/base.yaml
```

## MLOps services

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
dvc repro
dvc metrics show
python scripts/generate_drift_report.py
```

## Quality and serving

```powershell
ruff check .
mypy src
pytest
docker compose up --build
curl http://localhost:8000/health
```

## Continuous training

The workflow in `.github/workflows/retrain.yml` can be dispatched manually or scheduled. It validates data, runs backtests, and only marks a candidate as a champion if it improves WAPE by the configured minimum and passes quality gates. Add repository secrets only when connecting an external artifact store or model registry.

## Dataset provenance

The downloader fetches the public M5 archive from Zenodo and validates its SHA-256 after download. The original competition terms still apply; do not redistribute raw data in this repository.
