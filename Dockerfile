# uv 0.13.6, released 2026-10-27; this index built 2026-10-27.
FROM ghcr.io/astral-sh/uv:0.13.6@sha256:af22a52f5eafef3d78e551599d405c02df61919d18028f0cea8eda93bc9986d0 AS uv

# Python 3.13.18, released 2026-10-25; this index built 2026-11-05.
FROM python:3.13.18-slim-bookworm@sha256:a5a7017efc5969e00ae2b91c8eb0631049a569652aa4ffc4501769049ae45c72 AS runtime
COPY --from=uv /uv /uvx /usr/local/bin/
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
# OCR for scanned PDF pages: pdftoppm renders a page, tesseract reads it. No version pins:
# Debian deletes the old version with each security update, and a pin would break the build.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-eng \
        poppler-utils \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 10001 app
COPY pyproject.toml uv.lock ./
COPY app ./app
COPY alembic.ini ./
COPY migrations ./migrations
RUN uv sync --locked --no-dev --no-editable \
    && chmod -R a+rX /opt/venv \
    && chown -R app:app /app
USER app
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-keep-alive", "2", "--timeout-graceful-shutdown", "15"]

# The fake OpenAI server for the Kubernetes demo, published beside the app image.
FROM runtime AS simulator
COPY --chown=app:app tests/support/provider_simulator.py ./tests/support/provider_simulator.py
EXPOSE 8080
CMD ["python", "tests/support/provider_simulator.py", "--host", "0.0.0.0", "--port", "8080"]

FROM runtime AS test
USER root
COPY --chown=app:app tests ./tests
COPY --chown=app:app scripts ./scripts
COPY --chown=app:app observability/collector.verify.yaml ./observability/collector.verify.yaml
# Read by tests/test_ai_langfuse.py.
COPY --chown=app:app observability/collector.yaml observability/collector.langfuse.yaml ./observability/
COPY --chown=app:app compose.ai.langfuse.yaml ./
# Read by tests/test_delivery.py.
COPY --chown=app:app .github ./.github
COPY --chown=app:app Dockerfile ./
COPY --chown=app:app docker/postgres/Dockerfile ./docker/postgres/
# Read by the production stack tests.
COPY --chown=app:app compose.prod.yaml compose.restore-test.yaml ./
COPY --chown=app:app docker/edge ./docker/edge
COPY --chown=app:app docker/systemd ./docker/systemd
# Read by the GitOps script tests.
COPY --chown=app:app deploy ./deploy
RUN uv sync --locked --no-editable \
    && chmod -R a+rX /opt/venv \
    && chown -R app:app /app
USER app
CMD ["pytest", "--cov=app", "--cov-report=term-missing"]
