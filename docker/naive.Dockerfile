# The "before" image, kept only to measure what the production Dockerfile saves. Do not deploy.
#
#   docker build -f docker/naive.Dockerfile -t fraud-api:naive .
#
# What is wrong with it on purpose:
#   - full python:3.12 base (compilers, headers) instead of slim
#   - one stage: uv and its cache stay in the final image
#   - dev tools installed (pytest, ruff, pre-commit)
#   - runs as root
#   - COPY . . before installing: any code change re-installs every dependency
# The train group (torch and friends) is left out here too, to keep the build short. With it, the
# "before" size would be much bigger still.
FROM python:3.12

COPY --from=ghcr.io/astral-sh/uv:0.13.14 /uv /bin/uv
WORKDIR /app
COPY . .
RUN uv sync --frozen --no-group train

ENV MODEL_DIR=/app/models/latest
EXPOSE 8000
CMD ["uv", "run", "--no-sync", "uvicorn", "fraud_detection.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
