# Fraud detection: from raw data to a production ML service

Flags fraudulent credit card transactions. Built step by step into a tested, containerized,
monitored and automatically retrained ML service on Kubernetes and AWS.

**Status:** model v1 done. A LightGBM model catches **95% of fraud** on unseen months and
cuts the cost of fraud on the test period from **$853,720 to $32,387**. Progress by week is in
[STEPS.md](STEPS.md).

## Quick start

```bash
uv sync
uv run pytest
uv run python -m fraud_detection.data.pipeline                 # raw CSV -> clean data + report
uv run python -m fraud_detection.model.train                   # train, compare, save the model
uv run python -m fraud_detection.model.predict <file.csv>      # score new transactions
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

## Project layout

```
src/fraud_detection/data/   data pipeline: load, clean, validate, report
src/fraud_detection/model/  split, features, evaluate, train, predict
configs/                    training config
tests/                      data quality, feature, evaluation and end-to-end tests
docs/decisions.md           why things are built the way they are
STEPS.md                    what gets built each week
```

## Development

```bash
uv run pre-commit install      # ruff runs on every commit
uv run ruff check . && uv run ruff format .
```
