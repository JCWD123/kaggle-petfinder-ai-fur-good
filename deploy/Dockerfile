# ==============================================================================
# FurFund Studio — Multi-Stage Single-Process Production Dockerfile
# Stage 1 (`frontend-builder`): Builds React/Vite/Tailwind SPA (Node 22 Alpine — discarded)
# Stage 2 (`runtime` — default VPS target): Lean Python 3.11-slim non-root server expecting
#          explicit read-only artifact/data volume mounts (enforced by FURFUND_REQUIRE_LIVE_ML=true)
# Stage 3 (`standalone-spaces` — optional target): Copies an approved release bundle & curated
#          thumbnails at build time for self-contained Hugging Face Spaces Docker deployments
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
    FURFUND_REQUIRE_LIVE_ML=true \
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

# Create non-root runtime user and mount points (artifacts & data mounted read-only at runtime)
RUN groupadd --system furfund && useradd --system --gid furfund --create-home furfund \
    && mkdir -p /app/storage /app/artifacts/release /app/data \
    && chown -R furfund:furfund /app/storage /app/webapp

USER furfund

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; port = os.environ.get('FURFUND_PORT', '8000'); resp = urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=4); assert resp.status == 200" || exit 1

CMD ["sh", "-c", "uvicorn webapp.backend.main:app --host 0.0.0.0 --port ${FURFUND_PORT:-8000} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]


# Optional self-contained target for Hugging Face Spaces Docker SDK.
# Build from a Space staging context that includes the verified release bundle & curated thumbnails:
#   docker build -f deploy/Dockerfile --target standalone-spaces \
#     --build-arg SPACE_RELEASE_DIR=space_bundle/release \
#     --build-arg SPACE_DATA_DIR=space_bundle/data -t furfund-spaces .
FROM runtime AS standalone-spaces
USER root
ARG SPACE_RELEASE_DIR=space_bundle/release
ARG SPACE_DATA_DIR=space_bundle/data
ENV FURFUND_PORT=7860 \
    FURFUND_REQUIRE_LIVE_ML=true
COPY ${SPACE_RELEASE_DIR} /app/artifacts/release
COPY ${SPACE_DATA_DIR} /app/data
RUN chown -R furfund:furfund /app/artifacts /app/data
USER furfund
EXPOSE 7860
