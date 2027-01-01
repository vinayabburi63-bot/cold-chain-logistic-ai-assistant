# Cold Chain Logistics AI

The repository includes a React dashboard, a FastAPI service, a SQL Server-backed
shipment history, and a reproducible shipment-risk model. Predictions use
historical data bundled with the application; this project does not connect to
live carrier, vehicle, or IoT providers.

## Start the portable local stack

1. Install Docker Desktop with Docker Compose and copy `.env.example` to `.env`.
   Set strong, non-empty values for both SQL passwords; if using the local SA
   account, `SQL_SERVER_PASSWORD` must match `MSSQL_SA_PASSWORD`. Keep `.env`
   private and never commit actual credentials.
2. Start the SQL Server, API, and dashboard:

   ```powershell
   docker compose up --build -d
   ```

   Compose uses SQL Server Developer edition for local evaluation; use a
   properly licensed SQL Server edition for any production deployment.

3. Load the bundled CSV into SQL Server. Ingestion validates its full schema,
   timestamps, numeric values, and risk labels before creating/replacing the
   `dbo.supply_chain` table:

   ```powershell
   docker compose exec api python load_data.py
   ```

   This command replaces the contents of that table. Back up any operational
   data before running it again. To ingest a compatible CSV instead, place it
   under `./data` and set `SHIPMENT_DATASET_PATH` in `.env` to its
   `/app/data/...` path. Compose uses that same file for model training.

4. Open <http://localhost:5173>. The API health and interactive documentation
   are available at <http://localhost:8000/health> and
   <http://localhost:8000/docs>.

The first request to `/shipments/risk-model` or `/shipments/predict-risk`
trains the model if no current artifact exists. The artifact is cached in the
`risk-models` volume and rebuilt if the configured dataset changes. To train or
refresh it explicitly inside the API container:

```powershell
docker compose exec api python -m ml.train_risk_model
```

To stop the stack without deleting its SQL Server or model volumes:

```powershell
docker compose down
```

## Run locally without Docker

Use Python 3.12, install the API dependencies in `requirements-api.txt`
(`requirements.txt` also includes the repository's other AI and dashboard
tools), install the Microsoft ODBC Driver 18 for SQL Server, and configure the
SQL Server settings in a private `.env`. Start the API with
`python -m uvicorn backend.main:app --reload`; run `python load_data.py` after
the database is available. In another terminal, run `cd frontend`, `npm ci`,
and `npm run dev`. Set `VITE_API_URL` if the API is not at
`http://localhost:8000`. Predictive-model endpoints can run without SQL Server
configuration, but the existing analytics dashboard and CSV ingestion require
an available SQL Server.

## Train and evaluate the model

```powershell
python -m ml.train_risk_model
```

Training sorts records by timestamp, uses the earliest 80% of distinct
timestamps for fitting and the latest 20% as an untouched chronological
holdout (equal timestamps stay together), and reports macro-F1,
balanced accuracy, per-class metrics, and comparison with a majority-class
baseline. A fixed random seed, model settings, dataset SHA-256, split windows,
and holdout results are stored with the model.
On the bundled dataset, the measured macro-F1 is 0.2901 versus 0.2876 for the
majority-class baseline; balanced accuracy is 0.3340 versus 0.3333. Low Risk
recall is 0% and Moderate Risk recall is 0.4%. This does not demonstrate useful
operational prediction; do not use these estimates for shipment decisions
without representative data and independent validation.
On the bundled dataset, the measured macro-F1 is 0.2901 versus 0.2876 for the
majority-class baseline; balanced accuracy is 0.3340 versus 0.3333. Low Risk
recall is 0% and Moderate Risk recall is 0.4%. This does not demonstrate useful
operational prediction; do not use these estimates for shipment decisions
without representative data and independent validation.
The classification label in the supplied dataset is exactly determined by
`disruption_likelihood_score`; that score, the target, ETA/delay outcomes, and
fulfillment/cargo outcomes are deliberately excluded from prediction features.
Timestamp is used only to order the split. The explicit feature list and
excluded-column reasons live in `ml/risk_model.py`.

The API requires all 18 numeric prediction-time inputs. `/shipments/risk-model`
describes them, returns training reference values and feature ranges, and
reports measured holdout metrics. `/shipments/predict-risk` returns one
probability per risk class and a short local sensitivity explanation. Each
explanation changes one feature to its training median and measures the
resulting probability change; it is not causal, and correlated features can
overlap. Values outside the observed training range are accepted when they are
physically valid but are flagged in the response. The dashboard requires the
operator to confirm its entries reflect the shipment being assessed.

## Operational boundaries

The bundled CSV is historical and synthetic-looking; successful execution is
not evidence of operational accuracy. Validate the model on representative,
recent, independently labeled shipments and agree on alert thresholds before
using predictions for decisions. No live telematics, carrier, cloud, secrets
manager, or production SQL identity is configured here. For a shared
deployment, supply a dedicated least-privilege SQL account, strong externally
managed secrets, trusted TLS certificates (`SQL_SERVER_TRUST_CERT=no`), and
the exact browser origins in `CORS_ORIGINS`. The API does not implement user
authentication; place it behind an authenticated, access-controlled gateway
before exposing it outside a trusted network. Restrict access to model
artifacts; joblib artifacts must not be loaded from untrusted sources.

## Validation

Run focused backend tests with `python -m unittest discover -s tests`. Validate
the frontend with `cd frontend`, `npm run lint`, and `npm run build`.
