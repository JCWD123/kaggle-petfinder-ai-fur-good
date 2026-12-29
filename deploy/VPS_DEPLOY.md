# FurFund Studio — VPS-First Production Deployment Guide ($4–$5/mo Tier)

FurFund Studio runs as **one lean CPU-only container** (`FastAPI + Uvicorn + LightGBM + ONNX Runtime + SQLite WAL + compiled React SPA`) with **zero GPU cost** and **zero external database servers**.

---

## 1. Minimum Server Requirements
- **VPS Tier**: 1–2 vCPU, 1–2 GB RAM, 20 GB SSD (Ubuntu 22.04/24.04 or Debian 12 — ~$4–$5/mo on Hetzner, DigitalOcean, Vultr, or Linode).
- **Installed packages**: Docker + Docker Compose plugin, Nginx, Certbot (`python3-certbot-nginx`).

---

## 2. Prepare Data & Production ML Artifacts on VPS

```bash
sudo mkdir -p /srv/furfund/artifacts/release /srv/petfinder-data /var/www/certbot
```

Sync your read-only PetFinder dataset images/CSVs and production `artifacts/release/` bundle (`< 20 MB`) from your workstation:

```bash
# 1) Upload compact ML release bundle (<20 MB)
rsync -avz ./artifacts/release/ user@your-vps:/srv/furfund/artifacts/release/

# 2) Upload read-only shelter thumbnails/train_images + CSV metadata
rsync -avz /path/to/petfinder-adoption-prediction/ user@your-vps:/srv/petfinder-data/petfinder-adoption-prediction/
```

---

## 3. Configure Environment & Launch Single-Process Container

```bash
cd /srv/furfund/repo
cp .env.example .env
# Edit .env so:
#   FURFUND_ARTIFACTS_DIR=/srv/furfund/artifacts/release
#   PETFINDER_DATA_DIR=/srv/petfinder-data

docker compose -f deploy/docker-compose.yml --env-file .env up -d --build
```

Verify local container health and confirm `mode: "live_ml"`:

```bash
curl -s http://127.0.0.1:8000/health | jq .
curl -s http://127.0.0.1:8000/api/metrics/economics | jq '.latency_ms, .rss_memory_mb, .bundle_mb'
```

---

## 4. Enable HTTPS with Nginx + Let's Encrypt Certbot

```bash
sudo cp deploy/nginx-furfund.conf /etc/nginx/sites-available/furfund.conf
sudo sed -i 's/furfund.example.org/YOUR_DOMAIN_HERE/g' /etc/nginx/sites-available/furfund.conf
sudo ln -sf /etc/nginx/sites-available/furfund.conf /etc/nginx/sites-enabled/furfund.conf

# Issue initial TLS certificate (first comment ssl_certificate lines or run certbot --nginx directly)
sudo certbot --nginx -d YOUR_DOMAIN_HERE --non-interactive --agree-tos -m you@example.org

sudo nginx -t && sudo systemctl reload nginx
```

Verify automatic renewal timer:

```bash
sudo certbot renew --dry-run
```

---

## 5. Portability Note: Hugging Face Spaces (Docker SDK)

The same `deploy/Dockerfile` is directly portable to a free **Hugging Face Spaces Docker Space** as a secondary/mirror demo URL:
1. Set Space SDK to `docker` and `app_port: 7860` in the Space `README.md` YAML header.
2. Pass `FURFUND_PORT=7860` as a Space environment variable (handled automatically by the Dockerfile `CMD` and `HEALTHCHECK`).
3. Keep `artifacts/release/` (`< 20 MB`) + a curated thumbnail subset bundled inside the Space repo (zero secrets committed).
