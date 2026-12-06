# syntax=docker/dockerfile:1
FROM python:3.12.16-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python

WORKDIR /app

RUN pip install --no-cache-dir uv==0.13.12

# Install pinned runtime dependencies first so src/data edits keep this layer cached.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache

COPY README.md ./
COPY src ./src
COPY data ./data

RUN uv sync --frozen --no-dev --no-editable --no-cache \
    && useradd --system --uid 10001 --create-home appuser \
    && chown -R appuser:appuser /app

ENV PATH="/app/.venv/bin:$PATH"
USER appuser

ENTRYPOINT ["python", "-m", "yubi_bond"]
CMD ["--demo"]
