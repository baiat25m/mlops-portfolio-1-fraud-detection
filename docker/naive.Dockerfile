# The "before" image: written the way most people write their first Dockerfile.
# Only used to measure what the real Dockerfile saves. Do not deploy.
#   docker build -f docker/naive.Dockerfile -t fraud-api:naive .
#
# TODO: write it in ~7 lines, deliberately naive:
#   - full python:3.12 (not slim), one stage
#   - copy uv in the same way as the real Dockerfile
#   - workdir /app, COPY . . BEFORE installing
#   - uv sync --frozen --no-group train   (dev tools in, torch out so it builds in minutes)
#   - MODEL_DIR=/app/models/latest, port 8000
#   - CMD: uv run --no-sync uvicorn ... (as root, nothing changed)
