# ==============================================================================
# FurFund Studio — Multi-Stage Single-Process Production Dockerfile
# Stage 1: Builds React/Vite/Tailwind SPA (Node 22 Alpine — discarded at runtime)
# Stage 2: Lean Python 3.11-slim non-root FastAPI + CPU ONNX/LightGBM + SQLite WAL
# ==============================================================================

FROM node:22-alpine AS frontend-builder
WORKDIR /build/frontend

COPY webapp/frontend/package.json webapp/frontend/package-lock.json* ./
RUN npm ci --no-audit --no-fund

COPY webapp/frontend/ ./
RUN npm run build


FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    FURFUND_ARTIFACTS_DIR=/app/artifacts/release \
    PETFINDER_DATA_DIR=/app/data \
    FURFUND_DB_PATH=/app/storage/furfund.db \
    FURFUND_FRONTEND_DIST=/app/webapp/frontend/dist \
    FURFUND_PORT=8000

# Minimal native runtime libraries required by LightGBM (libgomp1) and OpenCV headless
RUN apt-get update && apt-get install -y --no-install-recommends \
      libgomp1 \
      libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY webapp/backend/requirements.txt ./webapp/backend/requirements.txt
RUN pip install --upgrade pip && pip install -r webapp/backend/requirements.txt

COPY webapp/backend ./webapp/backend
COPY --from=frontend-builder /build/frontend/dist ./webapp/frontend/dist

# Create non-root runtime user and writable SQLite WAL storage volume path
RUN groupadd --system furfund && useradd --system --gid furfund --create-home furfund \
    && mkdir -p /app/storage /app/artifacts/release /app/data \
    && chown -R furfund:furfund /app/storage /app/webapp

USER furfund

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; port = os.environ.get('FURFUND_PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=4).read()" || exit 1

CMD ["sh", "-c", "uvicorn webapp.backend.main:app --host 0.0.0.0 --port ${FURFUND_PORT:-8000} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]
