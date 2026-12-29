# FurFund Studio — VPS-First Production Deployment Guide ($6/mo 1 GiB Tier)

FurFund Studio runs as **one lean CPU-only container** (`FastAPI + Uvicorn + LightGBM + ONNX Runtime + SQLite WAL + compiled React SPA`) with **zero GPU cost** and **zero external database servers**.

---

## 1. Server Sizing & Requirements
- **Minimum VPS Tier**: **1 vCPU / 1 GiB RAM / 20 GB SSD** (e.g. DigitalOcean `$6/mo` Basic Droplet; comfortable headroom for `~250–370 MB` RSS RAM; `deploy/docker-compose.yml` enforces `cpus: "1.0"` and `mem_limit: 1024m`).
  - *Notes*: A `$4/mo` 512 MiB tier is viable only under strict single-worker low concurrency; **2 vCPU / 2 GiB RAM** is recommended for sustained multi-judge traffic.
- **Installed packages**: Docker + Docker Compose plugin, Nginx, Certbot.

---

## 2. Prepare Read-Only ML Release Bundle & Dataset Volumes on VPS

The default `runtime` Docker image contains **only** the backend code and compiled SPA (no baked models or dataset images). It enforces `FURFUND_REQUIRE_LIVE_ML=true`, so `GET /health` fails closed with HTTP `503` unless all 7 SHA256-verified release artifacts and all 5 manifest gates verify `PASS`.

```bash
sudo mkdir -p /srv/furfund/artifacts/release /srv/petfinder-data /var/www/certbot
```

Sync the verified release bundle (`~12.4 MB`) and read-only shelter images/CSV metadata from your workstation:

```bash
# 1) Upload verified ML release bundle (manifest.json + all 7 SHA256-verified artifacts)
rsync -avz ./artifacts/release/ user@your-vps:/srv/furfund/artifacts/release/

# 2) Upload read-only PetFinder.my train_images + CSV label metadata
rsync -avz /path/to/petfinder-adoption-prediction/ user@your-vps:/srv/petfinder-data/petfinder-adoption-prediction/
```

---

## 3. Configure `.env` & Launch Container

```bash
cd /srv/furfund/repo
cp .env.example .env
# Edit .env (git-ignored) so:
#   FURFUND_ARTIFACTS_DIR=/srv/furfund/artifacts/release
#   PETFINDER_DATA_DIR=/srv/petfinder-data
#   FURFUND_REQUIRE_LIVE_ML=true

docker compose -f deploy/docker-compose.yml --env-file .env up -d --build
```

Verify fail-closed readiness (MUST return HTTP `200`, `mode: "live_ml"`, and `all_gates_pass: true`) and smoke-test real photo scoring:

```bash
curl -fsS http://127.0.0.1:8000/health | jq .
curl -fsS http://127.0.0.1:8000/api/metrics/economics | jq '.mode, .cv_audit.all_gates_pass, .rss_memory_mb, .bundle_mb'
```

---

## 4. Two-Step HTTPS Bootstrap with Nginx + Certbot Webroot

Do **not** enable `deploy/nginx-furfund.conf` before TLS certificates exist (Nginx rejects missing certificate paths). Bootstrap HTTP-only first:

```bash
# Step 4A: Enable HTTP-only ACME webroot config
sudo cp deploy/nginx-furfund-http.conf /etc/nginx/sites-available/furfund-http.conf
sudo sed -i 's/furfund.example.org/YOUR_DOMAIN_HERE/g' /etc/nginx/sites-available/furfund-http.conf
sudo ln -sf /etc/nginx/sites-available/furfund-http.conf /etc/nginx/sites-enabled/furfund.conf
sudo nginx -t && sudo systemctl reload nginx

# Step 4B: Issue Let's Encrypt TLS certificate via Certbot webroot
sudo certbot certonly --webroot -w /var/www/certbot -d YOUR_DOMAIN_HERE --non-interactive --agree-tos -m you@example.org

# Step 4C: Switch symlink to full HTTPS + rate-limited production Nginx config
sudo cp deploy/nginx-furfund.conf /etc/nginx/sites-available/furfund-tls.conf
sudo sed -i 's/furfund.example.org/YOUR_DOMAIN_HERE/g' /etc/nginx/sites-available/furfund-tls.conf
sudo ln -sf /etc/nginx/sites-available/furfund-tls.conf /etc/nginx/sites-enabled/furfund.conf
sudo nginx -t && sudo systemctl reload nginx

# Verify automatic renewal
sudo certbot renew --dry-run
```

---

## 5. Optional Standalone Packaging: Hugging Face Spaces (`--target standalone-spaces`)

Because the default `runtime` image mounts artifacts at runtime (and excludes `artifacts/` and `data/` via `.dockerignore`), do **not** push the raw `runtime` stage to Hugging Face Spaces without artifacts.

Instead, prepare a Space staging directory containing the verified `release/` bundle (`~12.4 MB`) and curated shelter thumbnails, adjust the Space `.dockerignore` to allow `space_bundle/`, and build using the dedicated `standalone-spaces` target in `deploy/Dockerfile`:

```bash
docker build -f deploy/Dockerfile --target standalone-spaces \
  --build-arg SPACE_RELEASE_DIR=space_bundle/release \
  --build-arg SPACE_DATA_DIR=space_bundle/data \
  -t furfund-spaces .
```

Set `app_port: 7860` in the Space `README.md` YAML header; `standalone-spaces` defaults to `FURFUND_PORT=7860` and `FURFUND_REQUIRE_LIVE_ML=true`.
