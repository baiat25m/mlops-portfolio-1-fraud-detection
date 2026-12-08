# Week 3 walkthrough: PyTorch challenger, error analysis, API and tests

The `challenger-and-api` branch, step by step. For every step: **why** it exists, **when**
you'd do it in a real team, **what** was built, and **how** the code works, plus the
problems we hit on the way. Read it once top to bottom, then use the drill at the end.

## The big picture

```
week 2:  clean.parquet -> split -> features -> train.py -> models/latest/  (LightGBM champion)
                                                             |
week 3:                                                      |
  step 1  challenger.py  same split + features -> PyTorch net -> models/challenger/fraudnet.onnx
                         compare with the champion on the same numbers
  step 2  errors.py      champion on the test period -> which fraud is missed, and why
                         -> reports/error_analysis.md (generated) + docs/error-analysis.md (written)
  step 3  api/app.py     models/latest/ loaded once -> GET /health, GET /ready, POST /predict
  step 4  tests          conftest.py (shared data + model) -> challenger, errors and API tests
```

## Results

| | LightGBM (champion) | PyTorch challenger |
| --- | --- | --- |
| PR-AUC, test | **0.760** | 0.723 |
| Recall, test | **95%** | 85% |
| Cost of mistakes, test | **$32,387** | $43,949 |

Tests: 29 -> **47**. Commands added this week:

```bash
uv run python -m fraud_detection.model.challenger        # step 1
uv run python -m fraud_detection.model.errors            # step 2
uv run uvicorn fraud_detection.api.app:app --reload      # step 3, then open /docs
uv run pytest                                            # step 4
```

---

## Step 1: the PyTorch challenger and ONNX

### Why

The model in production is the **champion**. Any new idea is a **challenger**, and it
replaces the champion only if it wins a **fair** comparison: same data, same split, same
features, same way of choosing the threshold, same metrics. Change any of those and you
compare apples to oranges.

ONNX solves a different problem. PyTorch is big (hundreds of MB) and built for training.
**ONNX** is a standard file format for a trained model; **onnxruntime** runs it, and is
small and fast. Serving then doesn't need PyTorch: smaller Docker images (week 4) and
serving code that doesn't care which framework trained the model.

### When

- **Challenger:** whenever someone proposes a new model type, new features or new
  settings. Teams often run the challenger next to the champion for a while ("shadow
  mode") before switching. In week 16 you'll do this with a live canary.
- **ONNX:** when a deep-learning model goes to production, especially when inference speed
  or image size matters, or when the serving team uses a different language or framework.

### What

| File | Change |
| --- | --- |
| `src/fraud_detection/model/challenger.py` | New: network, training, ONNX export, comparison |
| `configs/train.yaml` | New `challenger:` section |
| `tests/conftest.py` | New: shared test data and a trained model |
| `tests/test_train.py` | Shorter: uses `conftest.py` |
| `tests/test_challenger.py` | New: 3 tests |

Output in `models/challenger/` (not committed):

| File | Holds |
| --- | --- |
| `fraudnet.onnx` | The trained network |
| `prep.joblib` | The fitted scaling + one-hot (the network needs the same preprocessing) |
| `metadata.json` | Threshold, features, input size, settings, library versions |
| `metrics.json` | Valid and test results, and the ONNX-vs-PyTorch check |

### How

**The config.** Everything about the network lives in YAML, like the rest of training:

```yaml
challenger:
  hidden: [64, 32]           # two hidden layers
  epochs: 5
  batch_size: 2048
  lr: 0.001
  output_dir: models/challenger
```

**`FraudNet`**: the w05 network, with the layer sizes from the config:

```python
layers = []
size = n_inputs
for width in hidden:  # [64, 32]
    layers += [nn.Linear(size, width), nn.ReLU()]
    size = width
layers.append(nn.Linear(size, 1))  # one logit per transaction
self.layers = nn.Sequential(*layers)
```

With `hidden=[64, 32]`: 20 inputs -> 64 -> ReLU -> 32 -> ReLU -> 1. Why 20 inputs? 6
numeric features + 14 categories one-hot encoded.

**`build_prep()`**: the same scaling and one-hot as `train.py`, with one difference:
`OneHotEncoder(..., sparse_output=False)`. scikit-learn normally returns a sparse matrix
(it stores only the non-zero values, which saves memory); a network needs a plain dense
array. It's fitted on **train only**, so nothing about valid or test leaks into the
scaling.

**`train_net()`**: the five-line loop from w05, over 925k rows in batches of 2,048 (about
450 steps per epoch):

```python
for xb, yb in loader:
    optimizer.zero_grad()  # 1. clear last step's gradients
    loss = loss_fn(model(xb), yb)  # 2-3. forward, then how wrong
    loss.backward()  # 4. gradients for every weight
    optimizer.step()  # 5. update the weights
```

- `BCEWithLogitsLoss`: binary cross-entropy that takes **logits** and applies the sigmoid
  inside, which is more stable than sigmoid + loss separately. So `FraudNet` must **not**
  apply a sigmoid itself (one of the classic bugs in the w05 guide).
- `Adam(lr=0.001)`: an optimizer that adapts the step size per weight. The usual default.
- Loss went 0.069 -> 0.019 -> 0.016 -> 0.014 -> 0.012: fast learning, then levelling off,
  still falling a little at epoch 5.

**`export_onnx()`**:

```python
torch.onnx.export(
    model,
    (torch.zeros(1, n_inputs),),  # an example input to trace the network
    path,
    input_names=["features"],
    output_names=["logit"],
    dynamic_shapes=({0: torch.export.Dim("batch")},),  # any number of rows
)
```

PyTorch runs the example input through the network, records every operation, and writes
them as an ONNX graph. `dynamic_shapes` marks dimension 0 (the rows) as variable; without
it the file would only accept exactly one row.

**`onnx_predict_proba()`**: runs the file with onnxruntime only:

```python
session = ort.InferenceSession(str(path))
(logits,) = session.run(None, {"features": x})
return 1 / (1 + np.exp(-logits[:, 0]))  # sigmoid by hand: no PyTorch needed
```

**`run()`**, the fair comparison:
1. Same `time_split` twice (train 2019, valid Jan-Feb 2020, test Mar-Jun 2020).
2. Same `build_features`, then `prep` fitted on train.
3. Train the network, export to ONNX.
4. **Verify the export**: compare ONNX and PyTorch probabilities on valid and log the
   largest difference (about 6e-7 on your Mac: identical in practice). An export can
   silently change a model; never assume, check.
5. Threshold from **valid** with the same `best_threshold` as the champion.
6. Metrics on valid and test with the same `evaluate`.
7. Save the four files.

### Problems we hit

| Problem | Cause | Fix |
| --- | --- | --- |
| `No module named 'onnxscript'` | Newer PyTorch exports ONNX through a new exporter that needs it | `uv add onnxscript` |
| Warning: `dynamic_axes` not recommended | The old way of saying "any number of rows" | `dynamic_shapes` instead |
| Warning: NumPy array not writable | `torch.from_numpy` shares memory with a read-only pandas array | `torch.tensor(...)`, which copies |
| `torchvision is not installed` lines | The exporter checks for image-model operators | Harmless: ignore |

### Verdict

The network gets close (test PR-AUC 0.723) but loses to LightGBM (0.760) on every number,
so **LightGBM stays champion** (recorded in `docs/decisions.md`). On tabular data,
gradient-boosted trees usually beat networks unless the network gets much more tuning or
richer features.

---

## Step 2: error analysis

### Why

"95% recall" sounds finished. But the 5% the model misses is never random, and the
**pattern** in it tells you what to build next. Without error analysis, the next idea is a
guess.

### When

After every new model, before deciding what to improve; whenever recall drops in
production; and before a business review ("what does the model still miss, and does it
matter?").

### What

| File | Job |
| --- | --- |
| `src/fraud_detection/model/errors.py` | Scores the test period, breaks recall down 3 ways, writes `reports/error_analysis.md` |
| `tests/test_errors.py` | 3 hand-made frauds: bands right, misses and money counted right |
| `docs/error-analysis.md` | The **written** analysis: what the numbers mean, why, what to try next |

The generated report lives in `reports/` (not committed: it can always be regenerated).
The written analysis lives in `docs/` and is committed: the numbers are a by-product, the
conclusions are the work.

### How

**`label_errors()`** adds three columns:

```python
out["amount_band"] = pd.cut(
    out["amt"],
    [0, 50, 200, 500, 1000, inf],
    labels=["< $50", "$50-200", "$200-500", "$500-1000", "> $1000"],
    right=False,
)
```

`pd.cut` puts each number into a bucket. `right=False` means each bucket includes its left
edge and excludes its right one: $50 goes to "$50-200", not "< $50". The time of day uses
the same trick on the hour, with "night" used for both ends of the day (22-24 and 0-4),
which is why that cut needs `ordered=False`.

**`recall_by(fraud, column)`** works on **fraud rows only** (recall is about the fraud you
catch, so legitimate rows don't belong here):

```python
grouped = fraud.groupby(column, observed=True)
table = pd.DataFrame(
    {
        "fraud": grouped.size(),  # frauds per group
        "caught": grouped["flagged"].sum(),  # flagged = 1 counts as caught
        "missed_usd": grouped.apply(lambda g: g.loc[g["flagged"] == 0, "amt"].sum()),
    }
)
table["recall"] = (table["caught"] / table["fraud"]).round(3)
```

`observed=True` skips buckets with no rows (otherwise an empty "> $1000" bucket in a
small sample would show up full of zeros).

**`run()`** reuses `predict.score()` to score the test period with the saved champion, so
the analysis sees exactly what production would see. `table.to_markdown()` (from the
`tabulate` package) turns each table into markdown for the report.

### What it found

| | Weakest | Strongest |
| --- | --- | --- |
| Time of day | afternoon, evening: 72% | night: 98% |
| Amount | $50-200: 74% | > $1,000: 100% |
| Category | travel: 68% | shopping_net, shopping_pos: 100% |

79 frauds missed out of 1,607, costing $12,212. **Median missed fraud: $21. Median
caught: $534.** The misses are small, in the daytime, in rare categories.

**Why** (the interview answer):
1. 1,357 of 1,607 frauds are at night, so night is the model's strongest clue, and daytime
   fraud looks normal.
2. Small misses are cheap **by design**: the cost-based threshold accepts a $20 miss rather
   than thousands of $5 false alarms.
3. Rare categories have few examples (travel: 19 frauds in four months).
4. Half the money lost is just 8 frauds of $500-1,000: those are the misses worth chasing.

**Next:** card history features (bursts on one card, amount vs the card's own average).
They may only use the card's **past**, or they leak.

---

## Step 3: the FastAPI service

### Why

A script that scores a CSV once a night isn't enough. Other systems (the payment flow, an
analyst's tool) need an answer **per transaction, over HTTP, within milliseconds**. An API
turns the model into a **service**: the heart of MLOps.

### When

Real-time scoring: payments, logins, recommendations, anything that must decide now. Batch
scoring (your `predict.py`) stays useful for nightly jobs; many teams have both, sharing
the same feature code.

### What

`src/fraud_detection/api/app.py` (and an empty `__init__.py` to make `api` a package).

| Endpoint | Question | Answer | Used by |
| --- | --- | --- | --- |
| `GET /health` | Is the process alive? | Always `200` | Kubernetes liveness probe: failing means restart it |
| `GET /ready` | Can it serve predictions? | `200`, or `503` with the reason | Kubernetes readiness probe: failing means send no traffic |
| `POST /predict` | Is this transaction fraud? | Probability, flag, model name, threshold | The payment system |

Why two checks: a pod can be **alive but not ready** (still loading, or the model file is
missing). Restarting it doesn't help; sending it traffic fails. Kubernetes needs to know
the difference (week 13).

### How

**1. The input contract: Pydantic**

```python
class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid")  # unknown fields are refused
    trans_num: str = Field(min_length=1)
    trans_date_trans_time: datetime  # "2020-06-21T02:13:00" -> a datetime
    amt: float = Field(gt=0, le=50_000)
    category: str
    city_pop: int = Field(ge=1)
    lat: float = Field(ge=-90, le=90)
    ...

    @field_validator("category")
    @classmethod
    def known_category(cls, value):
        if value not in schema.CATEGORIES:
            raise ValueError("unknown category; allowed: ...")
        return value
```

FastAPI checks every request against this class **before your function runs**. Anything
wrong gets a `422` listing each problem: which field (`loc`), what kind (`type`, such as
`missing` or `float_parsing`) and a message. It's the week 1 data contract applied to one
request at a time, and `schema.CATEGORIES` is reused, so the project still has one list of
categories.

The API accepts only the fields the features need, so it has its own contract and no longer
depends on `clean()`, which expected the label column (the known limit of `predict.py`).

**2. The output contract**

```python
class Prediction(BaseModel):
    trans_num: str
    fraud_proba: float
    is_flagged: bool
    model_name: str
    threshold: float
```

`response_model=Prediction` makes FastAPI check and document the response too.

**3. The factory**

```python
def create_app(model_dir: Path | None = None) -> FastAPI:
    model_dir = model_dir or Path(os.getenv("MODEL_DIR", "models/latest"))
    ...
    return app


app = create_app()  # the real app that uvicorn runs
```

A function that builds the app means tests can build one with a test model, or with a
missing model. `MODEL_DIR` from the environment is the week 1 config habit: in Docker and
Kubernetes you change it without touching code.

**4. Load once, at startup (lifespan)**

```python
@asynccontextmanager
async def lifespan(app):
    try:
        state["pipeline"], state["metadata"] = load_artifact(model_dir)
    except Exception as exc:
        state["error"] = f"model not loaded from {model_dir}: {exc}"
        logger.error(state["error"])
    yield  # the app serves requests here; code after yield runs at shutdown
```

Loading a model is slow, so it happens once, never per request. If it fails, the service
**still starts**: `/health` says alive, `/ready` says `503` and why. A crashing service
restarts forever and hides the reason; this one explains itself.

**5. `/predict`**

```python
row = pd.DataFrame([transaction.model_dump()])  # 1 request -> 1 row
features = build_features(row)[metadata["features"]]  # the SAME feature code
proba = float(state["pipeline"].predict_proba(features)[0, 1])
is_flagged = proba >= metadata["threshold"]  # threshold from the artifact
```

Reusing `build_features` means serving can't drift from training (no training-serving
skew). Retrain with new costs and the API picks up the new threshold with no code change.

**6. Logging.** `logging.basicConfig(...)` at the bottom of the file gives the app's logger
a handler (uvicorn only sets up its own loggers). Every prediction logs its `trans_num`,
amount, category, probability, flag and model: the record you need when someone asks "why
was my card blocked?". In week 5 the same events become metrics.

**HTTP status codes used:**

| Code | Meaning | When |
| --- | --- | --- |
| 200 | OK | Successful health, ready, predict |
| 422 | Unprocessable: your input is wrong | Pydantic rejected the request |
| 503 | Service unavailable: our side isn't ready | No model loaded |

422 is the client's problem, 503 is the server's. Monitoring alerts on 5xx, not on 4xx.

---

## Step 4: the tests

### Why

You checked the API by hand in `/docs`. Tests repeat those checks automatically on every
commit, and from week 8 CI runs them on every push. A change that breaks validation, model
loading or the response shape gets caught before anyone else sees it.

### When

Always, alongside the code. For a service the minimum is: the happy path, every way input
can be wrong, and every way the service itself can fail.

### What

| File | Tests |
| --- | --- |
| `tests/conftest.py` | Fixtures: `clean_data`, `config`, `trained_model_dir` |
| `tests/test_challenger.py` | 3: output shape, ONNX matches PyTorch, `run()` saves everything |
| `tests/test_errors.py` | 2: bands, recall and missed money |
| `tests/test_api.py` | 16: below |

### How

**`conftest.py`: build once, share everywhere.** pytest loads it automatically, and any
test asks for a fixture by naming it as a parameter. `scope="session"` means it's built
**once per test run**: one synthetic dataset, one trained model, reused by the train,
challenger and API tests. The whole suite runs in about 5 seconds.

**The API tests:**

| Test | Sends | Expects |
| --- | --- | --- |
| `test_health_and_ready` | GET both | `200`, "ready" |
| `test_predict_valid` | A correct transaction | `200`, probability 0-1, bool flag, model name |
| `test_invalid_values_rejected` (x5) | `amt` -5 and 0, unknown category, `lat` 123, empty `trans_num` | `422`, error names that exact field |
| `test_missing_field_rejected` | No `amt` | `422`, type `missing` |
| `test_wrong_types_rejected` (x3) | `amt="lots"`, `city_pop="big"`, time `"yesterday"` | `422` |
| `test_unknown_field_rejected` | Extra `is_fraud: 1` | `422` |
| `test_model_fails_to_load` | App pointed at an empty folder | `/health` 200, `/ready` 503 with the reason, `/predict` 503 |

Key pieces:
- **`TestClient`** calls the app in memory: no server, no network, fast and reliable.
- **`with TestClient(app) as c:`** runs the lifespan, so the model loads. Without `with`,
  startup never runs and every test would see "not ready".
- **`@pytest.mark.parametrize`** runs one test with several inputs.
- **`assert response.json()["detail"][0]["loc"][-1] == field`** checks the error points at
  the right field, not just that "something" failed.
- **`test_model_fails_to_load`** proves graceful degradation: it shows you think about
  failure, not just success.
- **`httpx2`** is the HTTP library the test client uses (the older `httpx` still works but
  warns).

---

## Packages added this week

| Package | Why |
| --- | --- |
| `torch` | Train the challenger |
| `onnx`, `onnxscript` | Export it to ONNX |
| `onnxruntime` | Run the ONNX file without PyTorch |
| `tabulate` | `DataFrame.to_markdown()` for the error report |
| `fastapi` | The API framework |
| `uvicorn` | The server that runs it |
| `httpx2` (dev) | The test client's HTTP library |

---

## Drill: say these out loud

1. What is a champion/challenger setup, and what makes a comparison fair?
2. Why export to ONNX? How do you know the export didn't change the model?
3. Why does `FraudNet` output a logit and not a probability?
4. The challenger lost. Was building it a waste?
5. What did the error analysis find, and why does the model miss those frauds?
6. Why are some misses acceptable?
7. `/health` vs `/ready`: what's the difference, and who uses each?
8. Why does the service start even if the model fails to load?
9. What happens when someone sends `amt: "lots"`? Which code checks it, and which status
   comes back?
10. How does the API avoid training-serving skew?
11. Why does the test use `with TestClient(...)`?
12. 422 vs 503: whose problem is each?

<details><summary>Short answers</summary>

1. The production model vs a new candidate; fair = same data, split, features, threshold
   method and metrics.
2. Serving needs only onnxruntime (small, fast, framework-free); `run()` compares ONNX and
   PyTorch probabilities and logs the largest difference (about 6e-7).
3. `BCEWithLogitsLoss` applies the sigmoid itself, more stably; a second sigmoid would be
   a bug. Serving applies the sigmoid after.
4. No: it showed the network isn't worth its cost yet, and the challenger setup and ONNX
   path are ready for the next idea.
5. Misses are small, daytime, rare categories: night is the strongest clue, small misses
   are cheap, rare categories have few examples.
6. The threshold is chosen by cost: a $20 miss is cheaper than thousands of $5 false
   alarms.
7. Alive vs able to serve; liveness probe (restart) vs readiness probe (traffic).
8. A crash loop hides the reason; this way `/ready` says why and Kubernetes holds traffic.
9. Pydantic, before the function runs: `422` with type `float_parsing` on `amt`.
10. It reuses `build_features` and takes the threshold and feature list from the artifact.
11. `with` runs the lifespan startup, which loads the model.
12. 422: the client sent bad input. 503: the server isn't ready.

</details>
