#!/usr/bin/env python3
"""Start FurFund Studio temporarily in fail-closed live_ml mode, capture 4 real 1440x900
screenshots via Playwright Chromium, compose a 1600x900 Kaggle Writeup cover image,
and cleanly shut down the server & temporary SQLite database.

Outputs under submission/assets/:
  - 01_shelter_triage.png
  - 02_uplift_photo_studio.png
  - 03_donate_glowup_twins.png
  - 04_ml_rigor_economics.png
  - cover_image_16x9.png
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = Path(
    os.environ.get("FURFUND_ARTIFACTS_DIR", r"D:\kaggle-petfinder-ai-fur-good\artifacts\release")
)
DATA_DIR = Path(os.environ.get("PETFINDER_DATA_DIR", r"D:\kaggle-data\petfinder-ai-fur-good"))
FRONTEND_DIST = Path(
    os.environ.get(
        "FURFUND_FRONTEND_DIST",
        r"D:\kaggle-petfinder-ai-fur-good\webapp\frontend\dist"
        if Path(r"D:\kaggle-petfinder-ai-fur-good\webapp\frontend\dist\index.html").exists()
        else str(REPO_ROOT / "webapp" / "frontend" / "dist"),
    )
)
ASSETS_DIR = REPO_ROOT / "submission" / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_for_live_ml(base_url: str, timeout_s: float = 45.0) -> dict:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        try:
            r = httpx.get(f"{base_url}/health", timeout=3.0)
            if r.status_code == 200:
                payload = r.json()
                if payload.get("mode") == "live_ml" and payload.get("all_gates_pass") is True:
                    return payload
                last_err = f"Unexpected health payload: {payload}"
            else:
                last_err = f"HTTP {r.status_code}: {r.text[:200]}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.5)
    raise RuntimeError(f"FurFund server failed to enter live_ml mode within {timeout_s}s: {last_err}")


def load_font(size: int, bold: bool = False, serif: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    candidates = []
    if mono:
        candidates = [
            r"C:\Windows\Fonts\consolab.ttf" if bold else r"C:\Windows\Fonts\consola.ttf",
            r"C:\Windows\Fonts\courbd.ttf" if bold else r"C:\Windows\Fonts\cour.ttf",
        ]
    elif serif:
        candidates = [
            r"C:\Windows\Fonts\georgiab.ttf" if bold else r"C:\Windows\Fonts\georgia.ttf",
            r"C:\Windows\Fonts\timesbd.ttf" if bold else r"C:\Windows\Fonts\times.ttf",
        ]
    else:
        candidates = [
            r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def add_rounded_shadow_card(
    canvas: Image.Image,
    img_path: Path,
    target_box: tuple[int, int, int, int],
    radius: int = 18,
    border_color: tuple[int, int, int] = (229, 221, 208),
) -> None:
    x0, y0, w, h = target_box
    src = Image.open(img_path).convert("RGBA")
    # Crop top portion cleanly matching target aspect ratio so UI header + main cards look crisp
    target_aspect = w / h
    sw, sh = src.size
    crop_h = min(sh, int(sw / target_aspect))
    cropped = src.crop((0, 0, sw, crop_h)).resize((w, h), Image.Resampling.LANCZOS)

    # Rounded mask
    mask = Image.new("L", (w, h), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.rounded_rectangle((0, 0, w - 1, h - 1), radius=radius, fill=255)

    # Soft drop shadow
    shadow_pad = 24
    shadow = Image.new("RGBA", (w + shadow_pad * 2, h + shadow_pad * 2), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.rounded_rectangle(
        (shadow_pad, shadow_pad + 6, shadow_pad + w, shadow_pad + h + 6),
        radius=radius,
        fill=(31, 36, 33, 52),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(14))
    canvas.alpha_composite(shadow, (x0 - shadow_pad, y0 - shadow_pad))

    # Paste rounded screenshot
    card = Image.new("RGBA", (w, h), (255, 255, 255, 0))
    card.paste(cropped, (0, 0), mask)
    cdraw = ImageDraw.Draw(card)
    cdraw.rounded_rectangle((0, 0, w - 1, h - 1), radius=radius, outline=border_color + (255,), width=2)
    canvas.alpha_composite(card, (x0, y0))


def compose_cover_image(triage_png: Path, studio_png: Path, glow_png: Path) -> Path:
    W, H = 1600, 900
    canvas = Image.new("RGBA", (W, H), (250, 247, 242, 255))  # #FAF7F2 warm editorial cream
    draw = ImageDraw.Draw(canvas)

    # Subtle warm background accents (non-gradient editorial blocks)
    draw.rectangle((0, 0, W, 10), fill=(200, 90, 50, 255))  # Terracotta top bar
    draw.rectangle((860, 10, W, H), fill=(243, 237, 227, 255))  # #F3EDE3 subtle right backdrop
    draw.line((860, 10, 860, H), fill=(229, 221, 208, 255), width=2)

    # Top pill badge
    f_badge = load_font(17, bold=True)
    badge_text = "PETFINDER.MY · AI FUR GOOD HACKATHON"
    draw.rounded_rectangle((68, 66, 488, 106), radius=20, fill=(243, 237, 227, 255), outline=(200, 90, 50, 255), width=2)
    draw.text((88, 75), badge_text, fill=(200, 90, 50, 255), font=f_badge)

    # Title & subtitle
    f_title = load_font(68, bold=True, serif=True)
    f_sub = load_font(25, bold=False)
    f_desc = load_font(20, bold=False)
    draw.text((68, 134), "FurFund Studio", fill=(31, 36, 33, 255), font=f_title)
    draw.text(
        (68, 222),
        "Zero-GPU Multimodal ML Fundraising Workbench",
        fill=(31, 111, 84, 255),
        font=f_sub,
    )
    draw.text(
        (68, 266),
        "Helping shelters spot 'invisible' 100+ day pets, upgrade listings\nvia monotone counterfactuals & ONNX Photo Clinic, and convert\ndonors with itemized RM care bills & Shelter Twins.",
        fill=(87, 96, 90, 255),
        font=f_desc,
        spacing=7,
    )

    # 4 Verified KPI Metric Cards (2x2 grid — honest offline vs live VPS attribution & fold vs student distinction)
    kpis = [
        ("0.77077", "5-Fold RescuerID ROC-AUC", "+0.03724 lift · ECE 0.00905", (31, 111, 84)),
        ("18.82208", "5-Fold INT8 ONNX OOF RMSE", "12-diag 0.87044 · 5.90 MB student", (200, 90, 50)),
        ("46.58 ms", "Live 1-vCPU VPS Triage p50", "Offline sum 26.77 ms · 12.40 MB", (31, 36, 33)),
        ("$6 / mo", "1 GiB CPU VPS / 1k Users", "RM 26.70/mo · $0/req · 2-gift ROI", (184, 50, 39)),
    ]
    f_kpi_val = load_font(34, bold=True, mono=True)
    f_kpi_lbl = load_font(16, bold=True)
    f_kpi_sub = load_font(14, bold=False)

    card_w, card_h = 356, 136
    gap_x, gap_y = 22, 22
    start_x, start_y = 68, 396
    for idx, (val, lbl, sub, accent) in enumerate(kpis):
        col = idx % 2
        row = idx // 2
        x = start_x + col * (card_w + gap_x)
        y = start_y + row * (card_h + gap_y)
        draw.rounded_rectangle(
            (x, y, x + card_w, y + card_h),
            radius=16,
            fill=(255, 255, 255, 255),
            outline=(229, 221, 208, 255),
            width=2,
        )
        draw.rounded_rectangle((x, y, x + 8, y + card_h), radius=4, fill=accent + (255,))
        draw.text((x + 24, y + 18), val, fill=accent + (255,), font=f_kpi_val)
        draw.text((x + 24, y + 66), lbl, fill=(31, 36, 33, 255), font=f_kpi_lbl)
        draw.text((x + 24, y + 94), sub, fill=(87, 96, 90, 255), font=f_kpi_sub)

    # Bottom verification strip (opaque light sage fill so text stays crisp high-contrast)
    f_foot = load_font(15, bold=True)
    draw.rounded_rectangle((68, 720, 802, 834), radius=14, fill=(232, 243, 238, 255), outline=(31, 111, 84, 255), width=2)
    draw.text(
        (90, 738),
        "ALL 5 FAIL-CLOSED GATES PASS · 100% OPEN-SOURCE STACK",
        fill=(31, 111, 84, 255),
        font=f_foot,
    )
    draw.text(
        (90, 770),
        "Zero RescuerID Leakage (5,595 rescuers) · SwapGuard PASS · CounterfactualGuard PASS\nApache-2.0 ViT-Tiny · Monotone LightGBM + TreeSHAP · Single-Process FastAPI + SQLite WAL",
        fill=(31, 36, 33, 255),
        font=load_font(14, bold=False),
        spacing=6,
    )

    # Right column: layered real live_ml WebApp UI screenshots
    add_rounded_shadow_card(canvas, triage_png, (898, 66, 650, 386))
    add_rounded_shadow_card(canvas, studio_png, (898, 474, 650, 380))

    # Small floating live tag cleanly above top-right screenshot
    draw.rounded_rectangle((1288, 22, 1548, 54), radius=16, fill=(31, 111, 84, 255))
    draw.text((1308, 30), "LIVE CPU ML · 14,993 PETS", fill=(255, 255, 255, 255), font=load_font(14, bold=True))

    out_path = ASSETS_DIR / "cover_image_16x9.png"
    canvas.convert("RGB").save(out_path, format="PNG", optimize=True)
    return out_path


def main() -> int:
    if not (ARTIFACTS_DIR / "manifest.json").exists():
        raise FileNotFoundError(f"Release manifest not found at {ARTIFACTS_DIR}")
    if not (FRONTEND_DIST / "index.html").exists():
        raise FileNotFoundError(f"Compiled frontend dist not found at {FRONTEND_DIST}")

    port = find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    tmp_dir = Path(tempfile.mkdtemp(prefix="furfund_capture_"))
    tmp_db = tmp_dir / "furfund_capture.db"

    env = os.environ.copy()
    env["FURFUND_ARTIFACTS_DIR"] = str(ARTIFACTS_DIR)
    env["PETFINDER_DATA_DIR"] = str(DATA_DIR)
    env["FURFUND_FRONTEND_DIST"] = str(FRONTEND_DIST)
    env["FURFUND_DB_PATH"] = str(tmp_db)
    env["FURFUND_REQUIRE_LIVE_ML"] = "true"
    env["PYTHONPATH"] = str(REPO_ROOT)

    server_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "webapp.backend.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "warning",
    ]
    proc = subprocess.Popen(server_cmd, cwd=str(REPO_ROOT), env=env)
    try:
        health = wait_for_live_ml(base_url)
        print(
            f"[capture] server live on {base_url} | mode={health['mode']} | "
            f"catalog={health['catalog_count']} | bundle={health['bundle_mb']} MB"
        )

        # Pick a high-risk pet with an actual photo for crisp studio & glow-up shots
        pets_resp = httpx.get(f"{base_url}/api/catalog/pets?min_risk=0.45&limit=12", timeout=10.0).json()
        featured = [p for p in pets_resp.get("featured_examples", []) if p.get("has_image")]
        if not featured:
            featured = [p for p in pets_resp.get("items", []) if p.get("has_image")]
        studio_pet_id = featured[0]["pet_id"] if featured else pets_resp["items"][0]["pet_id"]

        with sync_playwright() as p:
            browser = None
            last_launch_err = None
            for launch_kwargs in ({"channel": "msedge"}, {"channel": "chrome"}, {}):
                try:
                    browser = p.chromium.launch(headless=True, **launch_kwargs)
                    break
                except Exception as exc:
                    last_launch_err = exc
            if browser is None:
                raise RuntimeError(f"Could not launch Chromium/Edge/Chrome via Playwright: {last_launch_err}")
            context = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
            page = context.new_page()

            console_errors: list[str] = []
            page.on("pageerror", lambda e: console_errors.append(str(e)))

            # 1. Shelter Triage (/)
            page.goto(f"{base_url}/", wait_until="networkidle", timeout=30000)
            page.wait_for_timeout(1200)
            s1 = ASSETS_DIR / "01_shelter_triage.png"
            page.screenshot(path=str(s1), full_page=False)
            print(f"[capture] wrote {s1.name}")

            # 2. Uplift & Photo Studio (/studio) — run live photo clinic + slider uplift so deltas are active
            page.goto(f"{base_url}/studio?pet={studio_pet_id}", wait_until="networkidle", timeout=30000)
            page.wait_for_timeout(1200)
            # Click Run Live Photo Clinic / Analyze Current Photo if button present
            for btn_label in ("Analyze & Auto-Enhance", "Run Photo Clinic", "Auto-Enhance"):
                loc = page.get_by_role("button", name=btn_label)
                if loc.count() > 0 and loc.first.is_visible():
                    loc.first.click()
                    page.wait_for_timeout(1500)
                    break
            # Nudge PhotoAmt range slider up to 6 so counterfactual uplift shows visibly
            sliders = page.locator("input[type='range']")
            if sliders.count() > 0:
                sliders.first.fill("6")
                sliders.first.dispatch_event("change")
                page.wait_for_timeout(900)
            s2 = ASSETS_DIR / "02_uplift_photo_studio.png"
            page.screenshot(path=str(s2), full_page=False)
            print(f"[capture] wrote {s2.name}")

            # 3. Donate & Glow-Up Shelter Twins (/donate?tab=glowup)
            page.goto(f"{base_url}/donate?tab=glowup", wait_until="networkidle", timeout=30000)
            page.wait_for_timeout(1000)
            # Click the first instant real shelter pet sample button to run live ONNX + non-self Twins
            sample_btns = page.locator("div.grid.grid-cols-3 button")
            if sample_btns.count() > 0:
                sample_btns.first.click()
                page.wait_for_timeout(2000)
            s3 = ASSETS_DIR / "03_donate_glowup_twins.png"
            page.screenshot(path=str(s3), full_page=False)
            print(f"[capture] wrote {s3.name}")

            # 4. ML Rigor & Unit Economics (/economics) — now has live measured pet + photo latencies!
            page.goto(f"{base_url}/economics", wait_until="networkidle", timeout=30000)
            page.wait_for_timeout(1200)
            s4 = ASSETS_DIR / "04_ml_rigor_economics.png"
            page.screenshot(path=str(s4), full_page=False)
            print(f"[capture] wrote {s4.name}")

            browser.close()
            if console_errors:
                print(f"[capture][warn] page errors observed: {console_errors}")

        cover = compose_cover_image(s1, s2, s3)
        print(f"[capture] wrote {cover.name} ({cover.stat().st_size:,} bytes)")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(tmp_dir, ignore_errors=True)
        print("[capture] server stopped & temp DB cleaned up.")


if __name__ == "__main__":
    sys.exit(main())
