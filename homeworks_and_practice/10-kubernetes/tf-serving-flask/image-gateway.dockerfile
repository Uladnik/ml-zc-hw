FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY gateway.py ./
ENV PATH="/app/.venv/bin:$PATH"
ENV TF_SERVING_HOST="127.0.0.1:8500"
EXPOSE 9696
CMD ["gunicorn", "--bind", "0.0.0.0:9696", "--timeout", "30", "gateway:app"]