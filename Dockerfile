FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY src ./src

RUN uv sync --frozen --no-dev

ENV PYTHONUNBUFFERED=1
ENV PORT=8080
ENV DEFAULT_PARSER=gemini-pdf

EXPOSE 8080

CMD ["sh", "-c", "uv run uvicorn doc_intel.api:app --host 0.0.0.0 --port ${PORT:-8080}"]
