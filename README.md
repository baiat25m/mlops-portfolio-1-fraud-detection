# Fraud detection: from raw data to a production ML service

Flags fraudulent credit card transactions. Built step by step into a tested, containerized,
monitored and automatically retrained ML service on Kubernetes and AWS.

**Status:** model v1 served as an API in Docker, every prediction stored in Postgres. A LightGBM model catches **95% of fraud** on unseen months and
cuts the cost of fraud on the test period from **$853,720 to $32,387**. Progress by week is in
[STEPS.md](STEPS.md).

## Quick start

```bash
uv sync
uv run pytest
uv run python -m fraud_detection.data.pipeline                 # raw CSV -> clean data + report
uv run python -m fraud_detection.model.train                   # train, compare, save the model
uv run python -m fraud_detection.model.predict <file.csv>      # score new transactions
uv run python -m fraud_detection.model.challenger              # PyTorch challenger, ONNX export
uv run python -m fraud_detection.model.errors                  # which fraud is missed
uv run uvicorn fraud_detection.api.app:app --reload            # the API: open /docs
docker compose up --build -d                                   # API + Postgres in containers
```

The pipeline needs the data first (see below). It writes `data/processed/clean.parquet`
and a report at `reports/data_quality.md`. Training reads `configs/train.yaml` and writes
`models/latest/`. On a Mac, LightGBM needs `brew install libomp`.

## Data

[Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection)
(Kaggle). Synthetic, about 1.3 million transactions from Jan 2019 to Jun 2020, 0.58% fraud.

Download it and put `fraudTrain.csv` in `data/raw/`. Data is never committed (`/data/` is in
`.gitignore`). To read it from somewhere else, set `RAW_DATA_PATH`.

## How the pipeline works

```
raw CSV -> checks (report only) -> clean -> checks (block on any ERROR)
        -> stop if more than 5% of rows were dropped -> clean.parquet + report
```

| File | Job |
| --- | --- |
| `schema.py` | The data contract: columns, types, allowed values and ranges |
| `load.py` | Reads the raw CSV as it is |
| `clean.py` | Row-level fixes only, every change counted |
| `validate.py` | The checks; each returns issues instead of raising |
| `profiling.py` | Builds the data quality report |
| `pipeline.py` | Runs it all; config comes from environment variables |

## Model v1

Trained on 2019, model and threshold chosen on Jan-Feb 2020, reported on Mar-Jun 2020.
No period of the data is used for two jobs.

| Model | PR-AUC (valid) | PR-AUC (test) | Recall (test) | Cost of mistakes (test) |
| --- | --- | --- | --- | --- |
| No model | - | - | 0% | $853,720 |
| Dummy (fraud rate) | 0.007 | 0.006 | 0% | $853,720 |
| Logistic regression | 0.323 | 0.287 | 61% | $179,466 |
| **LightGBM** | **0.777** | **0.760** | **95%** | **$32,387** |

- **Features** are an allow-list built in `features.py`: log amount, log city population,
  hour, day of week, night flag, customer-merchant distance and category. Nothing from
  after the transaction, no personal data.
- **The threshold is chosen by cost**, not set to 0.5: a missed fraud costs its amount, a
  false alarm costs a $5 review. The cheapest threshold is 0.013, so the model flags
  generously: precision 27%, recall 95%.
- **On new data** (`fraudTest.csv`, Jun-Dec 2020, never seen): recall 94%, precision 20%.

| File | Job |
| --- | --- |
| `model/split.py` | Time-based split: train on the past, test on the future |
| `model/features.py` | The feature allow-list |
| `model/evaluate.py` | Metrics, cost of mistakes, threshold search |
| `model/train.py` | Fits every model, picks the champion, saves model + metadata + metrics |
| `model/predict.py` | Scores new transactions using only the saved artifact |
| `configs/train.yaml` | Dates, models, parameters and costs: change the config, not the code |

### PyTorch challenger

A small network (64 and 32 hidden units, 5 epochs) on the same split, features and
cost-based threshold, exported to ONNX so serving needs only onnxruntime. The ONNX file
gives the same probabilities as PyTorch (largest difference below 1e-6).

| Model | PR-AUC test | Recall test | Cost of mistakes, test |
| --- | --- | --- | --- |
| **LightGBM (champion)** | **0.760** | **95%** | **$32,387** |
| PyTorch challenger | 0.723 | 85% | $43,949 |

LightGBM stays champion. Which fraud it misses, and what to try next:
[docs/error-analysis.md](docs/error-analysis.md). In short, the misses are small, in the
daytime and in rare categories.

## API

```bash
uv run uvicorn fraud_detection.api.app:app --reload     # then open http://127.0.0.1:8000/docs
```

| Endpoint | Answer |
| --- | --- |
| `GET /health` | `200` while the process runs (liveness) |
| `GET /ready` | `200` once the model is loaded, `503` with the reason if not (readiness) |
| `POST /predict` | Fraud probability, flag, model name and threshold for one transaction |
| `GET /stats` | How many predictions are stored (`503` when `DATABASE_URL` is not set) |

The model loads once at startup from `MODEL_DIR` (default `models/latest`). Input is
validated with Pydantic: wrong types, missing or unknown fields and out-of-range values get
a `422` naming the field. Predictions reuse `build_features`, so serving can't drift from
training. Every prediction is logged, and when `DATABASE_URL` is set it is also stored in
Postgres with the full request (`api/store.py`). If the database is down, predictions still
work: the failure is logged and `/ready` shows it.

```bash
curl -X POST http://127.0.0.1:8000/predict -H "content-type: application/json" -d '{
  "trans_num": "t1", "trans_date_trans_time": "2020-06-21T02:13:00", "amt": 940.5,
  "category": "shopping_net", "city_pop": 3000,
  "lat": 40.0, "long": -90.0, "merch_lat": 40.3, "merch_long": -90.2}'
```

## Docker and Compose

```bash
cp .env.example .env                 # set POSTGRES_PASSWORD; .env is never committed
docker compose up --build -d         # api on :8000, Postgres on 127.0.0.1:5432
curl localhost:8000/ready            # {"status":"ready","model":"lightgbm","database":"connected"}
FRAUD_API_URL=http://localhost:8000 uv run pytest tests/integration -v
docker compose down                  # -v also deletes the stored predictions
```

The image needs a trained model in `models/latest/` (it is copied in at build time).

| Image | Download size | On disk | What changed |
| --- | --- | --- | --- |
| `fraud-api:naive` (`docker/naive.Dockerfile`) | 525 MB | 2.14 GB | full `python:3.12`, one stage, dev tools, root |
| `fraud-api:latest` (`Dockerfile`) | **162 MB** | **755 MB** | `python:3.12-slim`, multi-stage, serving dependencies only, non-root |

- **Multi-stage:** uv and the build steps stay in the builder; the runtime stage gets only
  the finished virtual environment, `libgomp1` (LightGBM needs it on Linux) and the model.
- **Serving dependencies only:** torch, onnx and pyarrow are in the `train` group, so the
  image doesn't carry them (torch alone is over 500 MB, plus CUDA libraries on Linux).
- **Non-root:** the API runs as `appuser`. The health check calls `/ready`, so the container
  is healthy only once the model is loaded.
- **Compose:** the API waits for Postgres to pass `pg_isready`; data lives in the `db-data`
  volume. The password comes from `.env`, never from the image or git.

## Project layout

```
src/fraud_detection/data/   data pipeline: load, clean, validate, report
src/fraud_detection/model/  split, features, evaluate, train, predict, challenger, errors
src/fraud_detection/api/    the FastAPI service and the Postgres prediction store
configs/                    training config
tests/                      data, model, challenger, API and Postgres tests
tests/integration/          tests against the running Compose stack
Dockerfile                  production image; docker/naive.Dockerfile is the "before"
compose.yaml                API + Postgres
docs/decisions.md           why things are built the way they are
docs/error-analysis.md      which fraud the model misses
STEPS.md                    what gets built each week
```

## Development

`uv sync` installs everything (`dev` and `train` groups). The Docker image installs only the
main dependencies.

```bash
uv run pre-commit install      # ruff runs on every commit
uv run ruff check . && uv run ruff format .
TEST_DATABASE_URL=postgresql://fraud:<password>@localhost:5432/fraud uv run pytest   # + Postgres tests
```
