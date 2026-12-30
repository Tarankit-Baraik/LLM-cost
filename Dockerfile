# The full (not slim) image already has libgomp for LightGBM and curl for the embedding model.
FROM python:3.12
RUN pip install --no-cache-dir uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_NO_CACHE=1 OMP_NUM_THREADS=1
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev
COPY config.yaml ./
COPY src src
COPY api api
COPY artifacts/serving.joblib artifacts/serving.joblib
# Bake the embedding model in, so the first request does not wait for a download.
RUN .venv/bin/python -c "from src.features.prompt import encode; encode(['x'])" && useradd app
USER app
EXPOSE 8000
CMD [".venv/bin/python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
