# Fraud detection: from raw data to a production ML service

Flags fraudulent card transactions. The model catches **95% of fraud** on months it has never
seen and cuts the cost of fraud on that period from **$853,720 to $32,387**.

**Now:** data pipeline, LightGBM model, FastAPI service and Postgres prediction log, running in
Docker Compose. **Next:** monitoring, MLflow, CI/CD, Kubernetes, AWS ([STEPS.md](STEPS.md)).

```
raw CSV -> check + clean -> features -> train -> models/latest -> API (Docker) -> Postgres
```

## Run it

Get the [Kaggle dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) and put
`fraudTrain.csv` in `data/raw/`. On a Mac, LightGBM needs `brew install libomp`.

```bash
uv sync
uv run python -m fraud_detection.data.pipeline     # raw CSV -> clean data + quality report
uv run python -m fraud_detection.model.train       # train, compare, save to models/latest/

cp .env.example .env                               # set POSTGRES_PASSWORD
docker compose up --build -d --wait                # API on :8000 + Postgres
curl localhost:8000/ready
```

Score one transaction, or open http://localhost:8000/docs:

```bash
curl -X POST localhost:8000/predict -H "content-type: application/json" -d '{
  "trans_num": "t1", "trans_date_trans_time": "2020-06-21T02:13:00", "amt": 940.5,
  "category": "shopping_net", "city_pop": 3000,
  "lat": 40.0, "long": -90.0, "merch_lat": 40.3, "merch_long": -90.2}'
```

## Results

Trained on 2019, model and threshold chosen on Jan-Feb 2020, tested on Mar-Jun 2020.

| Model | PR-AUC | Recall | Cost of mistakes |
| --- | --- | --- | --- |
| No model | - | 0% | $853,720 |
| Logistic regression | 0.287 | 61% | $179,466 |
| PyTorch network (ONNX) | 0.723 | 85% | $43,949 |
| **LightGBM (served by the API)** | **0.760** | **95%** | **$32,387** |

- **The threshold is chosen by cost:** a missed fraud costs its amount, a false alarm costs a
  $5 review. That gives 0.013, so the model flags early: precision 27%, recall 95%.
- **On later data** (`fraudTest.csv`, Jun-Dec 2020): recall 94%, precision 20%.
- **No personal data** and nothing from after the transaction reaches the model.
- **What it still misses:** small, daytime fraud in rare categories
  ([error analysis](docs/error-analysis.md)).

## API

| Endpoint | Answer |
| --- | --- |
| `POST /predict` | Fraud probability, flag, model name and threshold |
| `GET /health` | `200` while the process runs |
| `GET /ready` | `200` once the model is loaded, `503` if not; also shows the database status |
| `GET /stats` | Number of stored predictions, `503` without a database |

Invalid input gets a `422` that names the field. If Postgres goes down, predictions still work
and `/ready` reports it.

## Docker image

| Image | Download | On disk |
| --- | --- | --- |
| Before: full Python, one stage, dev tools, root (`docker/naive.Dockerfile`) | 525 MB | 2.14 GB |
| **After: slim, multi-stage, serving dependencies only, non-root (`Dockerfile`)** | **162 MB** | **755 MB** |

## Tests

```bash
uv run pytest                                                              # fast, no Docker
FRAUD_API_URL=http://localhost:8000 uv run pytest tests/integration -v     # needs Compose running
```

## Layout

| Path | What |
| --- | --- |
| `src/fraud_detection/data/` | Load, clean, validate, report |
| `src/fraud_detection/model/` | Split, features, train, evaluate, predict, challenger |
| `src/fraud_detection/api/` | FastAPI service and Postgres prediction store |
| `configs/train.yaml` | Dates, models, parameters, costs |
| `docs/decisions.md` | Why things are built the way they are |
