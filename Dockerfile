FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

RUN apt-get update \
    && apt-get install --yes --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv==0.12.3

COPY pyproject.toml uv.lock setup.py MANIFEST.in README.md LICENSE.md ./
COPY wntr ./wntr
COPY ward ./ward
COPY examples ./examples
COPY migrations ./migrations

RUN uv sync --locked

ENV PATH="/app/.venv/bin:$PATH"