# Week 2 walkthrough: fraud model v1

From clean data to a trained, compared and saved model, plus a script that uses it. For
every step: **why** it exists, **when** you'd do it in a real team, **what** was built, and
**how** the code works, plus the problems we hit. Read it once, then use the drill.

## The big picture

```
data/processed/clean.parquet                (from week 1)
   |  split.py      train: 2019 | valid: Jan-Feb 2020 | test: Mar-Jun 2020
   v
features.py         allow-list: log_amt, log_city_pop, hour, day_of_week, is_night,
                    distance_km, category   (no future info, no personal data)
   |
train.py            fit dummy, logreg, lightgbm on train
                    -> threshold per model on valid (evaluate.py, by cost)
                    -> champion = best valid PR-AUC
                    -> every model reported on test
                    -> models/latest/: model.joblib, metadata.json, metrics.json
   |
predict.py          saved artifact -> score new transactions -> data/predictions.csv
```

Settings for a run (dates, models, parameters, costs) live in `configs/train.yaml`.

```bash
uv run python -m fraud_detection.model.train
uv run python -m fraud_detection.model.predict ~/Desktop/MLOps/datasets/fraud/fraudTest.csv
```

## Results

| Model | PR-AUC valid | PR-AUC test | Recall test | Cost of mistakes, test |
| --- | --- | --- | --- | --- |
| No model | - | - | 0% | $853,720 |
| Dummy | 0.007 | 0.006 | 0% | $853,720 |
| Logistic regression | 0.323 | 0.287 | 61% | $179,466 |
| **LightGBM** | **0.777** | **0.760** | **95%** | **$32,387** |

On brand-new data (`fraudTest.csv`, Jun-Dec 2020): recall 94%, precision 20%.
Training takes about 15 seconds; same data, config and seed give the same numbers to the
cent. Tests: 19 -> **29**.

---

## Step 1: `split.py`, train on the past, test on the future

### Why

In production the model always predicts the future. A **random** split lets it train on
fraud patterns from months it will later be "tested" on, so the test score looks better
than reality.

### When

Whenever data has a time order and the model will predict forward in time: fraud, demand,
churn, credit risk. Random splits are fine only when time truly doesn't matter.

### How

```python
def time_split(df, cutoff=CUTOFF):
    is_past = df[schema.TIMESTAMP_COLUMN] < pd.Timestamp(cutoff)
    return df[is_past], df[~is_past]
```

- `is_past` is a True/False column; `df[is_past]` keeps the True rows, `df[~is_past]` the
  rest (`~` flips True and False). Every row lands in exactly one part.
- `<` means a transaction exactly at midnight on the cutoff goes to **test**.
- The cutoff 2020-03-01 gives about 80/20 with nearly identical fraud rates (0.58% vs
  0.59%), checked on the data before choosing it.
- `train.py` uses it **twice**: first to cut off test, then to split the rest into train
  and valid.

### Tests (`test_split.py`)

Five rows, including one a second before the cutoff and one exactly at it (edge cases are
where off-by-one bugs live): train all before, test all on or after; no row lost or in both
(`isdisjoint` on the indexes, because a row in both would be leakage).

### Problem we hit

`pd.to_datetime(["2020-02-28", "2020-02-29 23:59:59"])` failed: **pandas 3 guesses the
date format from the first value** and then can't parse the rest. Fix: write every date in
the same format.

---

## Step 2: `features.py`, what the model may see

### Why

The model only knows what it's given. Two things can go wrong:
- **Leakage:** a feature using information from after the transaction looks brilliant in
  testing and fails in production.
- **Personal data:** names, street, card number, birth date. A privacy risk, and useless:
  a name doesn't predict fraud.

### When

Before the first model, and every time a feature is added. Feature review is part of code
review in serious teams.

### What

| Feature | Built from | Why |
| --- | --- | --- |
| `log_amt` | `amt` | The strongest signal; the log squashes $1-$28,949 so a few huge values don't dominate |
| `log_city_pop` | `city_pop` | Same squashing (23 to 2.9 million) |
| `hour` | timestamp | Fraud follows the clock |
| `day_of_week` | timestamp | 0 = Monday ... 6 = Sunday |
| `is_night` | hour | 1 between 22:00 and 03:59, when fraud clusters |
| `distance_km` | customer and merchant coordinates | Purchases far from home are more suspicious |
| `category` | `category` | Online shopping is riskier |

Left out on purpose: name, street, card number, birth date, `trans_num` (ids mean nothing
to a model), and gender and age (privacy and fairness risk for little gain).

### How

**An allow-list, not a block-list.** `build_features` creates a **new** table with only the
chosen columns, instead of dropping bad ones from the original. A personal column added to
the data next year can't slip through.

```python
features = pd.DataFrame(index=df.index)  # empty, same row labels as df
features["log_amt"] = np.log1p(df["amt"])  # log(1 + x): safe for $0
features["is_night"] = ((hour >= 22) | (hour < 4)).astype(int)
features["distance_km"] = haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])
```

- `np.log1p(x)` is log(1 + x): the +1 makes $0 safe, since log(0) is undefined.
- `haversine_km` is the standard distance on a sphere, working on whole columns at once.
  Know what it's for, not the formula.

### Tests (`test_features.py`)

The most important one: **only the allowed columns come out**, which proves the privacy
rule. Also hour, night flag and day of week; `log_amt` of 0 is 0; a point is 0 km from
itself and one degree of latitude is about 111 km.

---

## Step 3: `evaluate.py`, judging the model in dollars

### Why

PR-AUC says how well the model **ranks** fraud. The business still has to choose a
**threshold**: block anything above what probability? Too low and analysts drown in false
alarms; too high and fraud gets through. The right answer depends on what each mistake
costs.

### When

Whenever a model makes yes/no decisions with unequal costs: fraud, medical screening,
spam, credit approval. A default of 0.5 is almost never right.

### How

| Mistake | Cost |
| --- | --- |
| Missed fraud (false negative) | The transaction amount: the bank refunds it |
| False alarm (false positive) | A $5 review (in `configs/train.yaml`) |

```python
def total_cost(y_true, flagged, amounts, fp_cost):
    missed = (y_true == 1) & (flagged == 0)
    false_alarms = (y_true == 0) & (flagged == 1)
    return amounts[missed].sum() + fp_cost * false_alarms.sum()
```

**`best_threshold`** tries 200 thresholds from 0.001 to 0.99 and keeps the cheapest
(`np.argmin` gives the position of the smallest cost):

```python
candidates = np.round(np.geomspace(0.001, 0.99, 200), 4)
```

`geomspace` puts more candidates at the low end. The first version used even steps (0.01,
0.02, ...) and the best threshold landed on the edge, 0.01: a sign the real best was lower.
LightGBM's fraud probabilities are tiny, so the search needs fine steps there.

**`evaluate`** returns PR-AUC, precision, recall, the threshold, the cost, and
`cost_without_model` (every fraud missed): the baseline that gives the savings meaning.

**PR-AUC, not ROC-AUC or accuracy:** with 0.6% fraud, a model that says "never fraud" is
99.4% accurate and useless. PR-AUC focuses on how well the rare class is found; random
guessing scores the fraud rate.

### Tests (`test_evaluate.py`)

Cost counts missed fraud and false alarms; the search prefers one $5 false alarm over
missing a $20 fraud (work it out by hand once); `evaluate` returns all six keys.

---

## Step 4: `configs/train.yaml`, change the config, not the code

### Why

An experiment should be a config change you can read in a diff ("lr 0.05 -> 0.1"), not a
code change buried in Python.

### What

```yaml
seed: 42
data:   {clean_path: data/processed/clean.parquet}
split:  {valid_from: "2020-01-01", test_from: "2020-03-01"}
models:
  compare: [dummy, logreg, lightgbm]
  params:                    # per model: each model has its own settings
    logreg: {C: 1.0}
    lightgbm: {n_estimators: 300, learning_rate: 0.05, num_leaves: 31}
costs:  {false_positive: 5.0}
output: {model_dir: models/latest}
```

Parameters are **per model** because of the week 4 practice crash: `C` (a logistic
regression setting) passed to a random forest.

### Problem we hit

The file was saved in `config/`, the code looked in `configs/`: `FileNotFoundError`. Fix:
`mv config configs` (plural is the convention: the folder will hold more configs).

---

## Step 5: `train.py`, the competition

### Why

This is where everything connects: data -> split -> features -> several models -> the best
-> its threshold -> saved. Three ideas make it trustworthy.

**1. Three periods, three jobs.**

| Part | Period | Rows | Used for |
| --- | --- | --- | --- |
| train | 2019 | 925k | Fitting every model |
| valid | Jan-Feb 2020 | 100k | Choosing the champion and its threshold |
| test | Mar-Jun 2020 | 272k | Only the final report |

Choosing the model or threshold on test tunes to it, and the test score stops being an
honest estimate. Test is the exam you sit once.

**2. Baselines first.** The dummy shows what "knowing nothing" scores (the fraud rate).
Logistic regression is the simple real model. LightGBM must beat both to justify itself.

**3. Every model treated the same way:** same data, same steps, same threshold method,
same metrics. Otherwise the comparison means nothing.

### When

The first real model of any project, and every retraining after. In week 6 the same flow
logs to MLflow; in week 23 it runs on a schedule and only registers a model that beats the
champion.

### How

```python
def build_model(name, params, seed):
    if name == "dummy":
        return DummyClassifier(strategy="prior")
    if name == "logreg":
        return LogisticRegression(class_weight="balanced", max_iter=1000, **params)
    if name == "lightgbm":
        return LGBMClassifier(random_state=seed, verbose=-1, **params)
```

- `strategy="prior"` always predicts the training fraud rate.
- `class_weight="balanced"` makes the rare fraud rows count more in the logistic loss.
- `verbose=-1` silences LightGBM's training chatter; `random_state` keeps it reproducible.

```python
def build_pipeline(model):
    prep = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline([("prep", prep), ("model", model)])
```

One object holds the preprocessing **and** the model: scaling statistics are learned on
train only, and prediction always transforms data the same way.

`run(config)`:
1. `time_split` twice -> train, valid, test.
2. Dicts keyed by part: `x["train"]`, `y["valid"]`, `amt["test"]` (instead of nine
   variables).
3. For each model: build -> fit on train -> probabilities on valid and test -> threshold
   from **valid** -> metrics on both.
4. `champion = max(results, key=lambda n: results[n]["valid"]["pr_auc"])`: the k003/k005
   pattern in a real project.
5. `save_artifact` writes three files:

| File | Holds | Why |
| --- | --- | --- |
| `model.joblib` | The fitted pipeline | The model |
| `metadata.json` | Name, threshold, feature list, costs, split dates, library versions | Everything needed to make the same decision elsewhere |
| `metrics.json` | Every model's valid and test results | The report, and the bar the next model must beat |

`run()` takes a dict and `main()` reads the YAML, so tests can pass a config written in
the test itself.

### Why LightGBM wins here (and lost in the week 4 practice)

Real fraud depends on **combinations**: a large amount is normal for travel and suspicious
for groceries; night matters more online. Trees find combinations on their own; a linear
model needs them built by hand. The week 4 practice data came from a straight-line formula,
which suits logistic regression.

### Reading the numbers

- Dummy PR-AUC 0.007 = the fraud rate: the floor everything is measured against.
- LightGBM's threshold is **0.013**: a missed fraud costs about $500, a false alarm $5, so
  flagging anything slightly suspicious pays.
- Precision 27-31% is fine: two cheap false alarms per real catch.
- Valid 0.777 -> test 0.760: a small drop is healthy. A big one would mean overfitting to
  valid.

### Problem we hit

LightGBM failed to import on the Mac: `Library not loaded: libomp.dylib`. LightGBM trains
on several CPU cores with OpenMP, which macOS doesn't ship. Fix: `brew install libomp`. The
Docker image in week 4 needs the Linux equivalent (`libgomp1`).

---

## Step 6: `predict.py`, scoring new data

### Why

Training happens rarely; prediction happens all the time, in a different process. So
prediction must work from the **saved artifact alone**: never retrain, never recompute.

### When

Batch jobs (score yesterday's transactions overnight), backfills, and the base the API
builds on in week 3.

### How

```python
def score(df, model_dir=MODEL_DIR):
    pipeline = joblib.load(model_dir / "model.joblib")
    metadata = json.loads((model_dir / "metadata.json").read_text())
    features = build_features(df)[metadata["features"]]     # same code, saved column order
    proba = pipeline.predict_proba(features)[:, 1]
    return DataFrame({trans_num, fraud_proba, is_flagged: proba >= metadata["threshold"]})
```

- **Same `build_features` as training.** A separate copy of feature logic drifts over
  time: **training-serving skew**, one of the most common production bugs.
- **The threshold comes from the artifact**, so retraining with new costs needs no code
  change.
- **`score()` vs `main()`**: `score` is pure logic (data in, scores out), easy to test and
  reuse in the API; `main` handles the outside world (command-line argument, reading,
  writing). The INC-001 lesson: functions return data, `main()` does the I/O.
- The `len(sys.argv) != 2` guard prints a usage line instead of a crash.

**Known limit:** `main()` runs the week 1 `clean()`, which expects the label column, so
truly new transactions (without labels) wouldn't pass. The week 3 API fixes this with its
own input contract.

### Test (`test_train.py`)

3,000 synthetic rows with a planted pattern (large amount at night = fraud): train runs,
saves the three files, the champion isn't the dummy, and `score` returns valid
probabilities. One test covering the whole path; `tmp_path` keeps it away from your real
`models/`.

---

## Step 7: docs

- `README.md`: status, quick start (pipeline -> train -> predict), the results table.
- `docs/decisions.md`: three time periods; feature allow-list; cost-based threshold;
  LightGBM as champion.
- `STEPS.md`: the six week 2 boxes ticked.

---

## Workflow problems we hit this week

| Problem | Fix |
| --- | --- |
| Hours of a long session not logged (only one commit had `HOURS:`) | An `--allow-empty` log commit with the missing hours |
| Old merged branches piling up on GitHub | Deleted; new branches named by topic, not week number |

---

## Drill: say these out loud

1. Why split by time instead of randomly?
2. Why three periods instead of two?
3. How do you guarantee no personal data reaches the model?
4. Why is the threshold 0.013 and not 0.5?
5. Precision is 27%. Is that a problem?
6. Why PR-AUC and not accuracy?
7. Why did LightGBM win here but lose in the week 4 practice?
8. What does the artifact hold besides the model, and why?
9. What is training-serving skew, and how does `predict.py` avoid it?
10. Why put model settings in YAML?
11. Why is a baseline worth training at all?
12. Valid 0.777, test 0.760. Good or bad sign?

<details><summary>Short answers</summary>

1. The model predicts the future; a random split lets it see future patterns.
2. Choosing the model or threshold on test tunes to it; test must stay untouched.
3. An allow-list in `build_features`, proven by a test.
4. A missed fraud costs ~$500, a false alarm $5: the cheapest threshold flags generously.
5. No: each false alarm costs $5, each catch saves hundreds.
6. With 0.6% fraud, "never fraud" is 99.4% accurate; PR-AUC measures finding the rare class.
7. Real fraud depends on combinations, which trees find; the practice data was linear.
8. Threshold, feature list, costs, split, versions: everything to repeat the decision.
9. Different feature code in training and serving; `predict.py` reuses `build_features`.
10. Experiments become readable config diffs, not code changes.
11. It shows what "knowing nothing" scores, so improvements mean something.
12. Good: a small drop is normal; a large one would mean overfitting to valid.

</details>
