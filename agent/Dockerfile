ARG PYTHON_BASE_IMAGE=public.ecr.aws/docker/library/python:3.12-alpine@sha256:6d43704baacd1bfbe7c295d7f13079d5d8104ed33568873133f8fc69980419df
FROM ${PYTHON_BASE_IMAGE} AS builder

ARG UV_VERSION=0.11.29

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

RUN python -m pip install --no-cache-dir "uv==${UV_VERSION}"

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache

FROM ${PYTHON_BASE_IMAGE} AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:${PATH}"

RUN python -m pip uninstall --yes pip \
    && addgroup -g 10001 -S app \
    && adduser -u 10001 -S -D -H -s /sbin/nologin -G app app

WORKDIR /app

COPY --from=builder --chown=10001:10001 /app/.venv ./.venv
COPY --chown=10001:10001 outreach_agent ./outreach_agent

USER 10001:10001
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).read()"]

CMD ["uvicorn", "outreach_agent.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
