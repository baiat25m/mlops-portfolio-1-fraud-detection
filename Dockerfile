# Production image for the fraud API: multi-stage, slim, non-root, serving dependencies only.
# Fill in each TODO. Build from the repo root:  docker build -t fraud-api .

# ================= stage 1: builder =================
# TODO 1: base image python:3.12-slim, and name this stage "builder"

# TODO 2: copy the uv binary out of the image ghcr.io/astral-sh/uv:0.13.14 (file /uv) into /bin/uv

# TODO 3: set four ENV variables:
#   UV_COMPILE_BYTECODE=1  UV_LINK_MODE=copy  UV_PYTHON_DOWNLOADS=never  UV_PROJECT_ENVIRONMENT=/venv

# TODO 4: working directory /build

# TODO 5: copy ONLY pyproject.toml and uv.lock, then install the dependencies (not our code):
#   uv sync --frozen --no-default-groups --no-install-project

# TODO 6: copy README.md and src/, then install our package for real:
#   uv sync --frozen --no-default-groups --no-editable


# ================= stage 2: runtime =================
# TODO 7: a fresh python:3.12-slim

# TODO 8: install libgomp1 with apt in ONE RUN (update, install --no-install-recommends, clean lists)

# TODO 9: create a user "appuser" with uid 1000 and a home folder

# TODO 10: copy /venv from the builder stage, and models/latest/ to /srv/models/latest/

# TODO 11: ENV: put /venv/bin first on PATH, PYTHONUNBUFFERED=1, MODEL_DIR=/srv/models/latest

# TODO 12: switch to appuser, workdir /home/appuser, document port 8000

# TODO 13: HEALTHCHECK every 10s that calls http://127.0.0.1:8000/ready with python's urllib
#          (slim has no curl)

# TODO 14: start uvicorn: app fraud_detection.api.app:app, host 0.0.0.0, port 8000 (exec form)
