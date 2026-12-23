# Week 4 walkthrough: Docker and Compose

The `docker-compose` branch, step by step. For every step: **why** it exists, **when**
you'd do it in a real team, **what** was built, and **how** it works. Read it once top to
bottom, then use the drill at the end.

## The big picture

```
week 3:  models/latest/ -> api/app.py (uvicorn on your Mac)

week 4:
  step 1  pyproject.toml   main deps (serving) | dev group | train group (torch, onnx, pyarrow)
  step 2  Dockerfile       builder: uv sync main deps -> /venv
                           runtime: slim + libgomp1 + /venv + models/latest, user appuser
          docker/naive.Dockerfile   the "before", to measure the saving
  step 3  api/store.py     every /predict -> row in Postgres table `predictions`
          compose.yaml     api (our image) + db (postgres:17), healthchecks, volume, .env
  step 4  tests            test_store.py (real Postgres), test_api.py (DB on/off/down),
                           tests/integration/ (HTTP against the running Compose stack)
```

## Results

| | Before | After |
| --- | --- | --- |
| Image, download size | naive: 525 MB | production: 162 MB (69% smaller) |
| Image, on disk | naive: 2.14 GB | production: 755 MB (65% smaller) |
| Python packages installed | 83 (everything, incl. torch + CUDA on Linux) | 31 (serving only) |
| Serving env on disk, no torch | 487 MB (pyarrow still in main) | 287 MB |
| Runs as | root | `appuser` (uid 1000) |
| Predictions stored | only in the logs | Postgres, with the full request |
| Tests | 47 | 54 + 5 integration (skipped without Postgres / Compose) |

---

## Step 1: split the dependencies

### Why
The image installs `[project] dependencies`. In week 3 that list had torch, onnx and
onnxruntime, and the API imports none of them. torch's Linux wheel is about 500 MB and pulls
another ~3 GB of CUDA libraries on x86. pyarrow (166 MB) is only used to read and write
parquet in training. Shipping code you never run makes the image slow to build, pull and scan.

### When
As soon as one project has two jobs (train and serve). Real teams often go further and
split into two packages or two images: a training image and a serving image.

### What
| Group | Has | Installed by |
| --- | --- | --- |
| main | fastapi, uvicorn, lightgbm, scikit-learn, pandas, numpy, pyyaml, psycopg | everyone, incl. Docker |
| `dev` | pytest, ruff, pre-commit, httpx2 | `uv sync` on your Mac |
| `train` | torch, onnx, onnxruntime, onnxscript, tabulate, pyarrow | `uv sync` on your Mac |

### How
```bash
uv remove torch onnx onnxruntime onnxscript tabulate pyarrow
uv add --group train torch onnx onnxruntime onnxscript tabulate pyarrow
uv add "psycopg[binary]"
```
Then in `pyproject.toml`:
```toml
[tool.uv]
default-groups = ["dev", "train"]
```
- Without `default-groups`, `uv sync` installs only `dev`, and your challenger would break
  locally. With it, nothing changes on your Mac.
- In Docker, `uv sync --no-default-groups` installs main only.
- `psycopg[binary]` ships its own compiled libpq, so the image needs no `apt install libpq`.

---

## Step 2: the Dockerfile

### Why
"Works on my Mac" is not a deployment. The image is the unit that CI tests, Kubernetes runs
and AWS stores. Everything after this week (CI, k8s, EKS) moves this image around.

### When
Once the service works locally with tests. Before that you'd be debugging two things at once.

### What
`Dockerfile` (production) and `docker/naive.Dockerfile` (the "before", never deployed).

### How: the builder stage
```dockerfile
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.14 /uv /bin/uv
```
- `AS builder` names the stage, so the next stage can copy from it.
- `COPY --from=<image>` copies one file out of another image: uv's binary, no pip install.
  The version is pinned, so builds don't change on their own.

```dockerfile
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/venv
```
| Variable | Why |
| --- | --- |
| `UV_COMPILE_BYTECODE=1` | writes `.pyc` files at build time: faster container start |
| `UV_LINK_MODE=copy` | real files, not links into uv's cache (the cache isn't in the final image) |
| `UV_PYTHON_DOWNLOADS=never` | use the image's Python 3.12, never download another one |
| `UV_PROJECT_ENVIRONMENT=/venv` | put the env at `/venv`, a fixed path the runtime stage copies |

```dockerfile
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups --no-install-project
COPY README.md ./
COPY src/ src/
RUN uv sync --frozen --no-default-groups --no-editable
```
This is the cache-order lesson from topic 06:
- Dependencies first. That layer only rebuilds when `pyproject.toml` or `uv.lock` change.
  Change a line in `app.py` and the build skips straight to the last two steps.
- `--frozen`: use `uv.lock` exactly; fail if it's out of date instead of resolving again.
- `--no-install-project`: dependencies only, our code isn't copied yet.
- `README.md` is needed because hatchling reads `readme = "README.md"` when it builds our package.
- `--no-editable`: install our package as real files inside `/venv`. An editable install
  would only point at `/build/src`, which doesn't exist in the runtime stage.

### How: the runtime stage
```dockerfile
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
```
- A fresh, clean base. Nothing from the builder comes along unless we copy it.
- LightGBM needs OpenMP. On your Mac that's `brew install libomp`; on Debian it's `libgomp1`.
  The LightGBM wheel only contains `lib_lightgbm.so`. Without this line: `OSError:
  libgomp.so.1: cannot open shared object file`.
- One `RUN` with `rm -rf /var/lib/apt/lists/*` so the apt index never lands in a layer.

```dockerfile
RUN useradd --create-home --uid 1000 appuser
COPY --from=builder /venv /venv
COPY models/latest/ /srv/models/latest/
ENV PATH="/venv/bin:$PATH" PYTHONUNBUFFERED=1 MODEL_DIR=/srv/models/latest
USER appuser
```
- Non-root: if someone breaks into the app, they're a normal user, not root in the container.
  Kubernetes clusters often refuse root containers.
- `/venv/bin` first on `PATH`, so `uvicorn` and `python` are the venv's.
- `PYTHONUNBUFFERED=1`: logs appear in `docker logs` immediately.
- The model is baked in (decision record). It must exist before you build: train first.

```dockerfile
HEALTHCHECK ... CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=4)"]
CMD ["uvicorn", "fraud_detection.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
```
- slim has no curl, so the check uses Python's standard library. `urlopen` raises on a 503,
  so the check fails until the model is loaded.
- `/ready`, not `/health`: healthy means "can score", not just "process alive".
- Exec form (`["..."]`) so uvicorn is PID 1 and receives the stop signal, and
  `--host 0.0.0.0` so traffic from outside the container reaches it.

### `.dockerignore`
Keeps `data/` (gigabytes), `.venv`, `.git`, `.env`, `tests/`, `docs/` out of the build
context. Note `models/*` then `!models/latest/`: ignore every model folder except the one we
serve. If you ignored `models/` completely, `COPY models/latest/` would fail.

### The naive Dockerfile
Full `python:3.12`, one stage, `COPY . .` first, dev tools, root. It's what most people write
first. It exists only so the README's before/after numbers are real.

---

## Step 3: Postgres logging and Compose

### Why
Logs scroll away. A table of every prediction is the base for everything in the monitoring
weeks: drift (compare requests with training data), real performance (join with fraud labels
when they arrive), audits ("why was this transaction blocked on June 21?").

### When
From the first production model. You can't go back and log last month.

### What
- `src/fraud_detection/api/store.py`: `PredictionStore` with `init_schema`, `save`, `count`.
- `app.py`: reads `DATABASE_URL`; saves after each prediction; new `GET /stats`; `/ready`
  shows `database: connected | disabled | error: ...`.
- `compose.yaml`, `.env.example`.

### How: the table
| Column | Type | Why |
| --- | --- | --- |
| `id` | `BIGSERIAL` | auto number; BIG because a busy API passes 2 billion rows |
| `created_at` | `TIMESTAMPTZ DEFAULT now()` | when, with time zone |
| `trans_num`, `amt`, `category` | columns | the fields you filter on most |
| `fraud_proba`, `is_flagged` | columns | what the model said |
| `model_name`, `threshold` | columns | which model said it: needed once there are two |
| `request` | `JSONB` | the full input, to replay or analyse later |

`CREATE TABLE IF NOT EXISTS` runs at every startup, safe to repeat. Real teams use migrations
(Alembic) once the schema starts changing.

### How: the code
```python
with psycopg.connect(self.url) as conn:
    conn.execute(INSERT, values)
```
- `%s` placeholders, never f-strings: psycopg sends values separately, so no SQL injection.
- The `with` block commits at the end (or rolls back on an error) and closes the connection.
- One connection per request is simple and fine for now. Week 5 load testing will show the
  cost; the fix is a connection pool (`psycopg_pool`).
- `Jsonb(request)` tells psycopg to send the dict as JSONB. `model_dump(mode="json")` turns
  the datetime into a string first, because JSON has no datetime type.

In `app.py`, the save is wrapped in `try/except`: if Postgres is down, the client still gets
its score and the error goes to the log (decision record). Invalid requests never reach
`predict()`, since Pydantic returns 422 first, so they're never stored.

### How: compose.yaml
```yaml
api:
  build: .
  environment:
    DATABASE_URL: postgresql://fraud:${POSTGRES_PASSWORD}@db:5432/fraud
  depends_on:
    db:
      condition: service_healthy
db:
  image: postgres:17
  environment:
    POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:?set POSTGRES_PASSWORD in .env}
  ports: ["127.0.0.1:5432:5432"]
  volumes: [db-data:/var/lib/postgresql/data]
  healthcheck:
    test: ["CMD-SHELL", "pg_isready -U fraud -d fraud"]
```
- `@db:5432`: inside the Compose network, the service name is the hostname.
- `condition: service_healthy`: the API starts only after `pg_isready` passes. Plain
  `depends_on` only waits for the container to *start*, not for Postgres to accept connections.
- `${POSTGRES_PASSWORD:?...}`: Compose reads `.env` and refuses to start with a clear message
  if the variable is missing.
- `127.0.0.1:5432`: Postgres reachable from your Mac (for `psql` and the store tests), but
  not from your network.
- The `db-data` volume keeps the rows when containers are removed. `docker compose down -v`
  deletes it.

---

## Step 4: the tests

| File | Runs against | Skipped unless |
| --- | --- | --- |
| `tests/test_api.py` (+3 tests) | TestClient, no DB / DB down / DB lost after startup | never |
| `tests/test_api.py::test_predictions_are_logged` | TestClient + real Postgres | `TEST_DATABASE_URL` |
| `tests/test_store.py` (3 tests) | real Postgres | `TEST_DATABASE_URL` |
| `tests/integration/test_compose.py` (5 tests) | real HTTP to the Compose stack | `FRAUD_API_URL` |

- **Database down:** `postgresql://x@localhost:1/x` points at a port where nothing listens.
  The test proves `/predict` still answers 200 and `/stats` says 503.
- **Integration tests** use only `urllib`, like a real client would. They check health,
  readiness (model *and* database), one score, that 3 predictions add exactly 3 rows, and
  that a 422 adds none.
- Why skip instead of fail: `uv run pytest` must stay fast and work without Docker. CI
  (week 6) will start Compose and set the variables.

### The bug we found by breaking it
With all tests green, `docker compose stop db` showed `/ready` still answering `connected`.
The status was saved once at startup and never checked again. Fix: `store.ping()` on every
`/ready` call, with `connect_timeout=2` so a hanging database can't hang the API. The
regression test makes the database work at startup and fail later. Lesson: test what happens
when a dependency dies *while the service runs*, not only when it's missing at the start.

Verified in the sandbox before you got it: all 54 tests (Postgres ones included) pass
against a real Postgres, and the 5 integration tests pass against the API running from the
serving-only install (no torch, no pyarrow). The one thing not run there is `docker build`
itself, because the sandbox can't pull images. Your Mac is the first real build.

---

## Commands to run it

```bash
uv run python -m fraud_detection.model.train      # models/latest/ must exist
docker build -f docker/naive.Dockerfile -t fraud-api:naive .
docker build -t fraud-api .
docker images fraud-api                            # both sizes -> README table
cp .env.example .env                               # set a password
docker compose up --build -d
docker compose ps                                  # both "healthy"
curl localhost:8000/ready
FRAUD_API_URL=http://localhost:8000 uv run pytest tests/integration -v
docker compose exec db psql -U fraud -d fraud -c "select id, trans_num, fraud_proba, is_flagged from predictions order by id desc limit 5;"
docker compose exec api whoami                     # appuser
```

## Drill: say these out loud

1. Why is torch not in the serving image, and how does `uv sync` still install it on your Mac?
2. What's in the builder stage that never reaches the runtime stage?
3. Why `COPY pyproject.toml uv.lock` before `COPY src/`?
4. Why `--no-editable` in the second `uv sync`?
5. What breaks without `libgomp1`, and why doesn't your Mac need it?
6. Why does the health check call `/ready` and not `/health`?
7. `depends_on` vs `depends_on: condition: service_healthy`: what's the difference?
8. How does the API container find Postgres? Why not `localhost`?
9. Postgres is down. What does the client get from `/predict`? What does `/ready` say?
10. Why store the full request as JSONB if the main fields are already columns?
11. Where does the password live, and where does it never go?
12. Why are the integration tests skipped by default?
