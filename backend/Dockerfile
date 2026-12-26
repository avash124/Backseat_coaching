# The API image. Tracking runs on Modal, so there is no worker process.
#   API (default):  uvicorn on $PORT, or 8000 when PORT is unset
#   Migrations:     alembic upgrade head (Railway's pre-deploy command, see .railway/railway.ts)
# Build from backend/:  docker build -t nextup-backend .
FROM python:3.13.18-slim-trixie

COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /uvx /bin/

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1

WORKDIR /app

# Only the base dependencies from pyproject.toml, so no PyTorch or OpenCV. The lock has the exact
# versions that the API's tests ran with in CI, and hashes, so nothing else can get in.
COPY requirements.lock ./
RUN uv pip install --system --no-cache --require-hashes -r requirements.lock

COPY alembic.ini ./
COPY alembic ./alembic
COPY app ./app

RUN useradd --create-home --uid 10001 app
USER app

EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
