# Design decisions

Why things are the way they are. Newest first. Add one every time you choose between two
reasonable options; these become interview answers.

## 2026-12-23: `/ready` asks the database on every call

**Decision:** `/ready` pings Postgres each time (2-second limit) instead of repeating what it
saw at startup. A lost database is reported, but the status stays `200`.
**Why:** stopping Postgres while the API was running showed `/ready` still saying `connected`.
The status stays `200` because the API can still score; a `503` would stop all traffic to it.

## 2026-12-12: Training-only libraries live in a `train` dependency group

**Decision:** torch, onnx, onnxruntime, onnxscript, tabulate and pyarrow moved to
`[dependency-groups] train`. Local `uv sync` installs them (default groups); the image runs
`uv sync --no-default-groups`.
**Why:** the API never imports them. torch alone is over 500 MB (plus CUDA on Linux), and
every extra package is more to download, scan and patch.

## 2026-12-12: The model is copied into the image

**Decision:** `models/latest/` is baked in at build time; `MODEL_DIR` can still point elsewhere.
**Why:** one image = one model version, easy to roll back by tag. Loading from a model
registry or S3 at startup comes later (MLflow, AWS weeks).

## 2026-12-12: Storing a prediction never blocks it

**Decision:** if Postgres is down, `/predict` still answers; the error is logged, `/ready`
shows `database: error`, `/stats` returns `503`.
**Why:** the business needs the fraud score now; the audit log is important but secondary.
A failing log has to be visible, not silent, so it shows in `/ready` and the logs.

## 2026-12-12: The full request is stored as JSONB

**Decision:** each row keeps the main fields as columns plus the whole request as JSONB.
**Why:** columns make common queries easy; the full request lets later weeks replay
predictions, check drift and join with fraud labels when they arrive.

## 2026-12-08: LightGBM stays champion over the PyTorch challenger

**Decision:** keep LightGBM (test PR-AUC 0.760, cost $32,387) in production; the PyTorch
network (0.723, $43,949) stays a challenger.
**Why:** same split, features and threshold method, and it loses on every number. On
tabular data, gradient-boosted trees are usually stronger without heavy tuning.

## 2026-12-08: Models are exported to ONNX for serving

**Decision:** the challenger is saved as `fraudnet.onnx` and checked against PyTorch.
**Why:** serving needs only onnxruntime, not PyTorch, so images stay small and the serving
code doesn't care which framework trained the model.

## 2026-12-08: The API starts even when the model fails to load

**Decision:** a failed load is logged; `/health` stays `200`, `/ready` and `/predict`
return `503` with the reason.
**Why:** a crash loop hides the cause. Kubernetes keeps the pod but sends it no traffic,
and the reason is one request away.

## 2026-12-01: Three time periods: train, valid, test

**Decision:** train on 2019, choose the champion and its threshold on Jan-Feb 2020, report
on Mar-Jun 2020.
**Why:** choosing the model or threshold on the test set tunes to it, and the test score
stops being honest. A random split would let the model see future fraud patterns.

## 2026-12-01: Features are an allow-list without personal data

**Decision:** `build_features` builds a new table with only the chosen features. Name,
street, card number and birth date never reach the model; neither do gender or age.
**Why:** a block-list lets new personal columns slip through. Demographic features add
privacy and fairness risk for little gain on this data.

## 2026-12-01: The threshold is chosen by cost

**Decision:** pick the threshold with the lowest total cost on valid: a missed fraud costs
its amount, a false alarm costs $5 (`configs/train.yaml`).
**Why:** 0.5 is arbitrary. The business cares about money lost, and missed fraud (about
$500) costs far more than a review, so the model should flag generously.

## 2026-12-01: LightGBM is the champion

**Decision:** LightGBM (valid PR-AUC 0.777) over logistic regression (0.323).
**Why:** fraud depends on combinations (amount by category, hour by channel). Trees find
them on their own; a linear model would need them built by hand.

## 2026-11-02: Fraud detection on the Sparkov credit card dataset

**Decision:** use "Credit Card Transactions Fraud Detection Dataset" (Kaggle, kartik2112).
**Why:** real fraud data is never public. This one is synthetic but has readable columns
(merchant, category, amount, location) and 18 months of timestamps, so retraining and drift
can later use real time periods instead of simulated ones.

## 2026-11-02: Cleaning uses row-level rules only

**Decision:** `clean.py` never computes medians, means or outlier caps.
**Why:** those come from the whole dataset. Computing them before the train/test split leaks
test data into training. They belong in the model pipeline, fitted on training data only.

## 2026-11-02: Conflicting transaction IDs are quarantined, not resolved

**Decision:** rows sharing a `trans_num` but with different values are all dropped and logged.
**Why:** there's no way to know which copy is correct.

## 2026-11-02: Pipeline refuses if cleaning drops more than 5% of rows

**Decision:** `MAX_ROWS_DROPPED_SHARE = 0.05` in `schema.py`.
**Why:** a large drop means something upstream broke. Failing loudly beats "succeeding" on
a fraction of the data.
