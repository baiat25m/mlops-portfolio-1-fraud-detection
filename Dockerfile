# Production image for the fraud API: multi-stage, slim, non-root, serving dependencies only.
#
#   docker build -t fraud-api .
#   docker run --rm -p 8000:8000 fraud-api
#
# Needs models/latest/ in the build context: train first (uv run python -m fraud_detection.model.train).

# ---------- stage 1: builder (has uv, builds the virtual environment) ----------
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.14 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/venv

WORKDIR /build

# Dependencies first: this layer is reused until pyproject.toml or uv.lock changes.
# --no-default-groups: no dev, no train group, so no torch, no pyarrow, no pytest.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups --no-install-project

# Then our code, installed as a normal package (not editable: /build is not copied over).
COPY README.md ./
COPY src/ src/
RUN uv sync --frozen --no-default-groups --no-editable

# ---------- stage 2: runtime (only what is needed to run) ----------
FROM python:3.12-slim

# LightGBM needs the OpenMP runtime on Linux; its wheel does not include it.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 appuser

COPY --from=builder /venv /venv
# --chown: the app does not run as root, so it must own the model files to be sure it can read them.
COPY --chown=appuser:appuser models/latest/ /srv/models/latest/

ENV PATH="/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR=/srv/models/latest

USER appuser
WORKDIR /home/appuser
EXPOSE 8000

# /ready, not /health: the container is healthy only when the model is loaded.
# 4s: /ready waits up to 2s for a hanging database, and that alone must not make us unhealthy.
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=4)"]

CMD ["uvicorn", "fraud_detection.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
