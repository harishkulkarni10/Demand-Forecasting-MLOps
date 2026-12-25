# Architecture and portfolio narrative

The project separates exploratory notebooks from tested production code. Notebooks call package functions; they do not become the runtime system.

| Layer | Responsibility |
| --- | --- |
| Ingestion | Download/version source data, enforce expected files, retain a manifest. |
| Data quality | Pandera schemas, duplicate/key checks, date completeness and non-negative sales checks. |
| Feature store (local) | Parquet feature table keyed by `(series_id, date)` with causal lags, rolling values, price and calendar features. |
| Training | Global LightGBM model and seasonal-naive benchmark, MLflow run metadata and reproducible config artifacts. |
| Validation | Rolling-origin 28-day holdout, WAPE/MAE/bias and segment-level reports. |
| Decisioning | Lead-time demand, demand uncertainty proxy, safety stock, reorder point and order quantity. |
| Serving | FastAPI health, forecast and inventory endpoints; model is loaded once at process startup. |
| Operations | DVC stages, GitHub Actions, scheduled retraining, monitoring report and champion gate. |

### Modeling choices

M5 presents intermittent demand and a large hierarchy. A global tree model is intentional: it shares signal across SKUs while accepting price/calendar/promotion features. The baseline is seasonal naive (`y[t-7]`); no model is promoted without beating it on the same time split. Forecasts are recursive for the 28-day horizon, ensuring future actuals never leak into lag features.
