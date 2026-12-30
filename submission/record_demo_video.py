#!/usr/bin/env python3
"""Record and assemble the narrated <= 3-minute FurFund Studio Demo Video.

Drives the live production HTTPS deployment (https://petfinder.medai-zjgsu.cn)
through all 5 storyboard scenes of submission/DEMO_VIDEO_SCRIPT.md using
Playwright (Microsoft Edge) + Edge Neural TTS (with SAPI5 fallback) + ffmpeg.

Output: submission/assets/furfund_studio_demo.mp4 (1920x1080, 30fps, H.264/AAC)
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import Page, sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "submission" / "assets"
OUT_VIDEO = ASSETS_DIR / "furfund_studio_demo.mp4"
LIVE_BASE_URL = os.environ.get("FURFUND_DEMO_URL", "https://petfinder.medai-zjgsu.cn").rstrip("/")

FFMPEG = shutil.which("ffmpeg") or r"D:\minianaconda\Library\bin\ffmpeg.exe"
FFPROBE = shutil.which("ffprobe") or r"D:\minianaconda\Library\bin\ffprobe.exe"

# Exact spoken scripts matching submission/DEMO_VIDEO_SCRIPT.md (228 raw words)
SCENES: list[dict[str, str]] = [
    {
        "id": "scene1",
        "chapter": "01 / 05 · Problem & Observational Funding Gap",
        "callout": "14,993 Pets · 5,595 Rescuers · 27.99% Long-Stay  |  0 Photos: 62.46% vs 7+ Photos: 17.43% (3.6x Gap)",
        "narration": (
            "Across fifteen thousand PetFinder dot my listings, twenty-eight percent of shelter pets wait over one "
            "hundred days, especially adult, injured, and mixed-breed animals. Listings with seven or more photos "
            "show a three-point-six-fold lower observational long-stay rate. FurFund Studio turns that gap into "
            "low-cost fundraising."
        ),
    },
    {
        "id": "scene2",
        "chapter": "02 / 05 · Loop 1: Shelter Triage & Micro-Campaign Queue",
        "callout": f"Live Demo: {LIVE_BASE_URL}  ·  Calibrated Long-Stay Risk x Monthly RM Care Cost",
        "narration": (
            "Judges can test everything with zero uploads. On Shelter Triage, our eighty-seven-feature LightGBM "
            "model scores every pet strictly out-of-fold and ranks overlooked animals by long-stay risk times "
            "projected Ringgit care cost. Let's open Mocha directly in the Uplift Studio."
        ),
    },
    {
        "id": "scene3",
        "chapter": "03 / 05 · Loop 2: Uplift Studio, TreeSHAP & CPU ONNX Photo Clinic",
        "callout": "23 Immutable Traits Locked  ·  5.901 MB INT8 ONNX (12-Diag AUC 0.87044)  ·  EN / BM Cards",
        "narration": (
            "In Uplift Studio, exact TreeSHAP shows why Mocha faces high risk while locking twenty-three immutable "
            "traits against age-and-duration confounding. Clicking One-Click Auto-Enhance and Rescore runs our "
            "six-megabyte INT8 ONNX Photo Clinic locally on CPU, scoring twelve diagnostics and rescoring enhanced "
            "lighting. Monotone sliders preview model-based listing improvements and export bilingual English and "
            "Bahasa Melayu donation cards."
        ),
    },
    {
        "id": "scene4",
        "chapter": "04 / 05 · Loop 3: Itemized RM Milestones & Glow-Up Shelter Twins",
        "callout": "Itemized RM 25-180 Care Bills (Simulated Demo Pledges)  ·  64-d Cosine Non-Self Shelter Twins",
        "narration": (
            "On Donor Micro-Sponsor, itemized Ringgit care bills replace vague giving, recording simulated demo "
            "pledges in SQLite with instant receipts, ready for Stripe Malaysia, FPX, or DuitNow webhooks in "
            "production. Under Glow-Up Charity, pet owners score their own pet photo and match three visually "
            "similar elevated or high-risk Shelter Twins."
        ),
    },
    {
        "id": "scene5",
        "chapter": "05 / 05 · ML Rigor, Multi-Tier CPU Latency & $6/mo Economics",
        "callout": "0.77077 OOF ROC-AUC (+0.03724 Lift) · All 5 Gates PASS · 12.396 MB Bundle · $6/mo per 1k Users",
        "narration": (
            "Finally, ML Rigor and Economics audits everything live: zero-leakage five-fold RescuerID validation "
            "reaches zero-point-seven-seven ROC-AUC, passing every SwapGuard and CounterfactualGuard gate. "
            "Serving our twelve-point-four-megabyte bundle on a six-dollar CPU VPS, forty-seven milliseconds live "
            "triage and two hundred eighty-two megabytes RAM, breaks even after just two twenty-five-Ringgit "
            "donations a month."
        ),
    },
]


def _run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDERR:\n{proc.stderr}")
    return proc


def probe_duration(path: Path) -> float:
    proc = _run(
        [
            FFPROBE,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
    )
    return float(proc.stdout.strip())


async def _edge_tts_one(text: str, out_mp3: Path, voice: str = "en-US-AriaNeural") -> None:
    import edge_tts

    comm = edge_tts.Communicate(text=text, voice=voice, rate="+2%", pitch="+0Hz")
    await comm.save(str(out_mp3))


def synthesize_audio(work_dir: Path) -> dict[str, tuple[Path, float]]:
    """Synthesize all 5 scene narrations with one consistent Edge Neural voice (cached)."""
    cache_dir = Path(os.environ.get("FURFUND_VIDEO_CACHE_DIR", str(work_dir)))
    cache_dir.mkdir(parents=True, exist_ok=True)
    audio_map: dict[str, tuple[Path, float]] = {}
    for sc in SCENES:
        out_mp3 = cache_dir / f"{sc['id']}_aria.mp3"
        if out_mp3.exists() and out_mp3.stat().st_size > 4000:
            dur = probe_duration(out_mp3)
            print(f"[TTS] {sc['id']} loaded from cache ({dur:.2f}s)")
            audio_map[sc["id"]] = (out_mp3, dur)
            continue

        ok = False
        for voice, tries in (("en-US-AriaNeural", 8), ("en-US-JennyNeural", 4)):
            for attempt in range(tries):
                try:
                    asyncio.run(_edge_tts_one(sc["narration"], out_mp3, voice=voice))
                    if out_mp3.exists() and out_mp3.stat().st_size > 4000:
                        ok = True
                        break
                except Exception as exc:
                    print(f"[TTS] {sc['id']} voice={voice} attempt={attempt + 1} err={exc}")
                    time.sleep(1.5 + attempt * 0.4)
            if ok:
                print(f"[TTS] {sc['id']} synthesized via {voice}")
                break

        if not ok:
            out_wav = work_dir / f"{sc['id']}_voice.wav"
            safe_txt = sc["narration"].replace("'", "''")
            ps = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                "$s.SelectVoice('Microsoft Zira Desktop'); "
                "$s.Rate = 1; "
                f"$s.SetOutputToWaveFile('{out_wav}'); "
                f"$s.Speak('{safe_txt}'); "
                "$s.Dispose()"
            )
            _run(["powershell", "-NoProfile", "-Command", ps])
            _run([FFMPEG, "-y", "-i", str(out_wav), "-c:a", "libmp3lame", "-b:a", "192k", str(out_mp3)])
            print(f"[TTS] {sc['id']} synthesized via SAPI5 Zira")

        dur = probe_duration(out_mp3)
        print(f"  -> {sc['id']} audio duration = {dur:.2f}s")
        audio_map[sc["id"]] = (out_mp3, dur)
    return audio_map


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\georgiab.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\georgia.ttf",
        ]
    )
    for fp in candidates:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except OSError:
                pass
    return ImageFont.load_default()


def build_editorial_slide(
    img_path: Path,
    out_png: Path,
    *,
    chapter: str,
    banner_title: str | None = None,
    footer_text: str,
    full_bleed: bool = False,
) -> None:
    """Compose a crisp 1920x1080 warm archival-cream editorial frame."""
    W, H = 1920, 1080
    bg = (250, 247, 242)  # #FAF7F2 archival cream
    ink = (29, 36, 33)  # #1D2421
    terracotta = (200, 90, 50)  # #C85A32
    forest = (31, 111, 84)  # #1F6F54

    canvas = Image.new("RGB", (W, H), bg)
    src = Image.open(img_path).convert("RGB")

    if full_bleed:
        resized = src.resize((W, H), Image.Resampling.LANCZOS)
        canvas.paste(resized, (0, 0))
    else:
        top_pad = 102 if banner_title else 48
        bot_pad = 92
        side_pad = 64
        avail_w = W - 2 * side_pad
        avail_h = H - top_pad - bot_pad
        scale = min(avail_w / src.width, avail_h / src.height)
        nw, nh = int(round(src.width * scale)), int(round(src.height * scale))
        resized = src.resize((nw, nh), Image.Resampling.LANCZOS)
        ox = (W - nw) // 2
        oy = top_pad + (avail_h - nh) // 2

        draw = ImageDraw.Draw(canvas)
        # Subtle editorial frame shadow + border
        draw.rounded_rectangle(
            [ox - 10, oy - 10, ox + nw + 10, oy + nh + 10],
            radius=18,
            fill=(255, 255, 255),
            outline=(226, 218, 206),
            width=3,
        )
        canvas.paste(resized, (ox, oy))

        if banner_title:
            f_chap = _load_font(22, bold=True)
            f_title = _load_font(28, bold=True)
            cb = draw.textbbox((0, 0), chapter, font=f_chap)
            pill_w = (cb[2] - cb[0]) + 44
            pill_x1 = 64
            pill_x2 = pill_x1 + pill_w
            draw.rounded_rectangle([pill_x1, 24, pill_x2, 66], radius=21, fill=terracotta)
            draw.text((pill_x1 + 22, 32), chapter, fill=(255, 255, 255), font=f_chap)
            draw.text((pill_x2 + 24, 28), banner_title, fill=ink, font=f_title)

    # Crisp bottom lower-third pill
    draw = ImageDraw.Draw(canvas, "RGBA")
    bar_h = 58
    draw.rectangle([0, H - bar_h, W, H], fill=(29, 36, 33, 224))
    draw.rectangle([0, H - bar_h, 12, H], fill=forest)
    f_foot_b = _load_font(22, bold=True)
    f_foot = _load_font(21, bold=False)
    draw.text((34, H - bar_h + 15), chapter, fill=(246, 214, 198), font=f_foot_b)
    draw.text((640, H - bar_h + 15), footer_text, fill=(248, 246, 241), font=f_foot)
    canvas.save(out_png, "PNG")


def inject_demo_overlay(page: Page, chapter: str, callout: str) -> None:
    """Inject a crisp non-intrusive bottom chapter bar + animated pointer ring into the live page."""
    page.evaluate(
        """([chapter, callout]) => {
            const old = document.getElementById('furfund-demo-bar');
            if (old) old.remove();
            const bar = document.createElement('div');
            bar.id = 'furfund-demo-bar';
            Object.assign(bar.style, {
                position: 'fixed',
                left: '0',
                right: '0',
                bottom: '0',
                height: '44px',
                background: 'rgba(29, 36, 33, 0.90)',
                color: '#FAF7F2',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                padding: '0 22px',
                fontFamily: 'system-ui, -apple-system, Segoe UI, sans-serif',
                fontSize: '14px',
                zIndex: '999999',
                borderTop: '2px solid #C85A32',
                backdropFilter: 'blur(6px)',
                pointerEvents: 'none',
            });
            bar.innerHTML = `<span style="font-weight:700;color:#F6D6C6">${chapter}</span>`
                + `<span style="font-weight:500;color:#FAF7F2;opacity:0.95">${callout}</span>`;
            document.body.appendChild(bar);

            if (!document.getElementById('furfund-demo-cursor')) {
                const cur = document.createElement('div');
                cur.id = 'furfund-demo-cursor';
                Object.assign(cur.style, {
                    position: 'fixed',
                    width: '26px',
                    height: '26px',
                    borderRadius: '9999px',
                    border: '3px solid #C85A32',
                    background: 'rgba(200, 90, 50, 0.22)',
                    transform: 'translate(-50%, -50%)',
                    left: '-50px',
                    top: '-50px',
                    zIndex: '999999',
                    pointerEvents: 'none',
                    transition: 'left 0.28s ease-out, top 0.28s ease-out, transform 0.15s ease',
                    boxShadow: '0 0 0 4px rgba(250, 247, 242, 0.7)',
                });
                document.body.appendChild(cur);
            }
        }""",
        [chapter, callout],
    )


def move_cursor_to_locator(page: Page, locator: Any, *, click: bool = False, pulse_ms: int = 350) -> None:
    locator.wait_for(state="visible", timeout=25000)
    locator.scroll_into_view_if_needed(timeout=10000)
    page.wait_for_timeout(180)
    box = locator.bounding_box()
    if box:
        cx = box["x"] + box["width"] / 2
        cy = box["y"] + box["height"] / 2
        page.evaluate(
            """([x, y]) => {
                const c = document.getElementById('furfund-demo-cursor');
                if (c) { c.style.left = x + 'px'; c.style.top = y + 'px'; }
            }""",
            [cx, cy],
        )
        page.wait_for_timeout(380)
    if click:
        page.evaluate(
            """() => {
                const c = document.getElementById('furfund-demo-cursor');
                if (c) { c.style.transform = 'translate(-50%, -50%) scale(0.72)'; }
            }"""
        )
        locator.click(timeout=20000)
        page.wait_for_timeout(pulse_ms)
        page.evaluate(
            """() => {
                const c = document.getElementById('furfund-demo-cursor');
                if (c) { c.style.transform = 'translate(-50%, -50%) scale(1.0)'; }
            }"""
        )


def smooth_scroll(page: Page, target_y: int, steps: int = 16, step_ms: int = 45) -> None:
    cur_y = page.evaluate("window.scrollY")
    for i in range(1, steps + 1):
        y = cur_y + (target_y - cur_y) * (i / steps)
        page.evaluate(f"window.scrollTo(0, {int(y)})")
        page.wait_for_timeout(step_ms)


def wait_images_decoded(page: Page, timeout_s: float = 12.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        ready = page.evaluate(
            """() => {
                const imgs = Array.from(document.querySelectorAll('img'));
                if (imgs.length === 0) return true;
                return imgs.every(im => im.complete && im.naturalWidth > 0);
            }"""
        )
        if ready:
            return
        page.wait_for_timeout(250)


def safe_goto(page: Page, url: str, tries: int = 4) -> None:
    last_err: Exception | None = None
    for i in range(tries):
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=45000)
            try:
                page.wait_for_load_state("networkidle", timeout=20000)
            except Exception:
                pass
            return
        except Exception as exc:
            last_err = exc
            print(f"[NAV] retry {i + 1}/{tries} for {url}: {exc}")
            time.sleep(2.0)
    assert last_err is not None
    raise last_err


def record_scene_browser(
    work_dir: Path,
    scene_id: str,
    chapter: str,
    callout: str,
    actions_fn,
) -> tuple[Path, float, float]:
    """Record a single live Playwright Edge clip with automatic retry on transient network drops."""
    last_err: Exception | None = None
    for attempt in range(3):
        rec_dir = work_dir / f"rec_{scene_id}_try{attempt}"
        rec_dir.mkdir(parents=True, exist_ok=True)
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(channel="msedge", headless=True)
                ctx = browser.new_context(
                    viewport={"width": 1600, "height": 900},
                    record_video_dir=str(rec_dir),
                    record_video_size={"width": 1600, "height": 900},
                )
                t_ctx_open = time.monotonic()
                page = ctx.new_page()
                page.set_default_timeout(45000)

                t_start, t_end = actions_fn(page, t_ctx_open, chapter, callout)

                video = page.video
                ctx.close()
                browser.close()
                webm_path = Path(video.path())
            print(f"[REC] {scene_id}: raw={webm_path.name}, active=[{t_start:.2f}s .. {t_end:.2f}s] ({t_end - t_start:.2f}s)")
            return webm_path, t_start, t_end
        except Exception as exc:
            last_err = exc
            print(f"[REC] {scene_id} attempt {attempt + 1}/3 failed: {exc}")
            time.sleep(2.5)
    assert last_err is not None
    raise last_err


def scene2_actions(page: Page, t0: float, chapter: str, callout: str) -> tuple[float, float]:
    safe_goto(page, f"{LIVE_BASE_URL}/")
    page.wait_for_selector("text=Mocha", timeout=30000)
    wait_images_decoded(page)
    inject_demo_overlay(page, chapter, callout)
    page.wait_for_timeout(400)
    t_start = time.monotonic() - t0

    # Highlight navbar LIVE ML badge
    badge = page.locator("header").get_by_text("LIVE ML").first
    if badge.count() > 0:
        move_cursor_to_locator(page, badge)
    page.wait_for_timeout(2400)

    # Smooth scroll to filter bar & Invisible Pet Funding Queue
    smooth_scroll(page, 460, steps=18, step_ms=45)
    page.wait_for_timeout(3200)

    # Show queue cards ranked by Calibrated Risk x Monthly RM Care Cost
    smooth_scroll(page, 780, steps=16, step_ms=45)
    page.wait_for_timeout(3000)

    # Scroll back smoothly to Mocha in Zero-Upload Quick Launch & click
    smooth_scroll(page, 210, steps=16, step_ms=45)
    page.wait_for_timeout(1200)
    mocha_btn = page.get_by_role("button", name="Mocha").first
    if mocha_btn.count() == 0:
        mocha_btn = page.locator("button:has-text('Mocha')").first
    move_cursor_to_locator(page, mocha_btn, click=True, pulse_ms=500)
    page.wait_for_timeout(1800)
    t_end = time.monotonic() - t0
    return t_start, t_end


def scene3_actions(page: Page, t0: float, chapter: str, callout: str) -> tuple[float, float]:
    safe_goto(page, f"{LIVE_BASE_URL}/studio?pet=500327aed")
    page.wait_for_selector("text=Immutable Traits (Locked)", timeout=30000)
    # Wait for initial background Photo Clinic score to finish so the button is enabled
    page.wait_for_selector("text=12 Photo Diagnostics", timeout=30000)
    page.wait_for_selector("button:has-text('One-Click Auto-Enhance & Rescore'):not([disabled])", timeout=30000)
    wait_images_decoded(page)
    inject_demo_overlay(page, chapter, callout)
    page.wait_for_timeout(500)
    t_start = time.monotonic() - t0

    # 1. Highlight Immutable Traits (Locked) & TreeSHAP
    smooth_scroll(page, 180, steps=12, step_ms=40)
    imm = page.get_by_text("Immutable Traits (Locked)").first
    move_cursor_to_locator(page, imm)
    page.wait_for_timeout(2800)

    # 2. Click One-Click Auto-Enhance & Rescore (live INT8 ONNX on CPU VPS)
    enh_btn = page.locator("button:has-text('One-Click Auto-Enhance & Rescore')").first
    move_cursor_to_locator(page, enh_btn, click=True, pulse_ms=450)
    page.wait_for_selector("text=Auto-Enhance Rescore", timeout=35000)
    page.wait_for_timeout(2800)

    # Scroll slightly to show enhanced badge & 12 diagnostics
    smooth_scroll(page, 380, steps=14, step_ms=45)
    page.wait_for_timeout(2500)

    # 3. Drag Target Photo Count slider smoothly up to 6
    smooth_scroll(page, 210, steps=12, step_ms=40)
    page.wait_for_timeout(600)
    slider = page.locator('input[type="range"]').first
    move_cursor_to_locator(page, slider)
    for val in (3, 5, 6):
        slider.evaluate(
            """(el, v) => {
                const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
                setter.call(el, String(v));
                el.dispatchEvent(new Event('input', { bubbles: true }));
                el.dispatchEvent(new Event('change', { bubbles: true }));
            }""",
            val,
        )
        page.wait_for_timeout(1200)
    page.wait_for_timeout(1500)

    # 4. Scroll down to show TreeSHAP + Shareable Donation Card EN -> BM toggle
    smooth_scroll(page, 700, steps=18, step_ms=45)
    page.wait_for_timeout(2000)
    bm_btn = page.get_by_role("button", name="BM", exact=True).first
    if bm_btn.count() > 0:
        move_cursor_to_locator(page, bm_btn, click=True, pulse_ms=400)
    page.wait_for_timeout(2500)
    t_end = time.monotonic() - t0
    return t_start, t_end


def scene4_actions(page: Page, t0: float, chapter: str, callout: str) -> tuple[float, float]:
    safe_goto(page, f"{LIVE_BASE_URL}/donate")
    page.wait_for_selector("text=Tab A", timeout=30000)
    page.wait_for_selector("text=Deworming", timeout=30000)
    wait_images_decoded(page)
    inject_demo_overlay(page, chapter, callout)
    page.wait_for_timeout(500)
    t_start = time.monotonic() - t0

    # 1. Scroll gently to itemized Malaysian RM care bills & click Fund/Add RM 25 (never match RM 250/mo pet cards!)
    smooth_scroll(page, 280, steps=14, step_ms=45)
    page.wait_for_timeout(1800)
    fund_btn = page.locator("button:has-text('Fund RM 25'), button:has-text('Add RM 25')").first
    move_cursor_to_locator(page, fund_btn, click=True, pulse_ms=450)
    page.wait_for_selector("text=Transparent Impact Receipt", timeout=25000)
    smooth_scroll(page, 560, steps=16, step_ms=45)
    page.wait_for_timeout(3200)

    # 2. Switch to Tab B · Glow-Up Charity
    smooth_scroll(page, 0, steps=14, step_ms=40)
    page.wait_for_timeout(500)
    tab_b = page.locator("button:has-text('Tab B')").first
    move_cursor_to_locator(page, tab_b, click=True, pulse_ms=400)
    page.wait_for_selector("text=Glow-Up Your Pet for Charity", timeout=20000)
    page.wait_for_timeout(1200)

    # 3. Click first zero-upload sample pet button & wait for live ONNX + 3 non-self Shelter Twins
    sample_btn = page.locator("button:has(img)").first
    move_cursor_to_locator(page, sample_btn, click=True, pulse_ms=450)
    page.wait_for_selector("text=Shelter Twins", timeout=30000)
    wait_images_decoded(page)
    page.wait_for_timeout(2000)
    smooth_scroll(page, 460, steps=18, step_ms=45)
    page.wait_for_timeout(4200)
    t_end = time.monotonic() - t0
    return t_start, t_end


def scene5_actions(page: Page, t0: float, chapter: str, callout: str) -> tuple[float, float]:
    safe_goto(page, f"{LIVE_BASE_URL}/economics")
    page.wait_for_selector("text=Section 1", timeout=30000)
    page.wait_for_selector("text=PASS", timeout=30000)
    inject_demo_overlay(page, chapter, callout)
    page.wait_for_timeout(500)
    t_start = time.monotonic() - t0

    # 1. Highlight Measured Live Telemetry cards
    page.wait_for_timeout(2200)
    # 2. Scroll to Section 3 (Frozen CV & 5 Green PASS Gates) first so it matches narration order!
    smooth_scroll(page, 940, steps=20, step_ms=45)
    page.wait_for_timeout(4800)

    # 3. Smooth scroll back to Section 1 & Section 2 ($6/mo VPS + 2-gift break-even)
    smooth_scroll(page, 310, steps=20, step_ms=45)
    page.wait_for_timeout(4500)
    t_end = time.monotonic() - t0
    return t_start, t_end


def make_still_video(img_png: Path, duration_s: float, out_mp4: Path) -> None:
    _run(
        [
            FFMPEG,
            "-y",
            "-loop",
            "1",
            "-framerate",
            "30",
            "-i",
            str(img_png),
            "-t",
            f"{duration_s:.3f}",
            "-vf",
            "scale=1920:1080:flags=lanczos,format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-an",
            str(out_mp4),
        ]
    )


def probe_stream_duration(path: Path, codec_type: str) -> float:
    proc = _run(
        [
            FFPROBE,
            "-v",
            "error",
            "-select_streams",
            "v:0" if codec_type == "video" else "a:0",
            "-show_entries",
            "stream=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
    )
    return float(proc.stdout.strip())


def fit_browser_clip(
    webm_path: Path,
    t_start: float,
    t_end: float,
    target_dur: float,
    out_mp4: Path,
) -> None:
    """Frame-accurately trim loading frames, gently time-fit, and pad cleanly to exact target_dur."""
    webm_dur = probe_duration(webm_path)
    safe_start = max(0.0, min(t_start, max(0.0, webm_dur - 1.5)))
    safe_end = min(webm_dur, max(safe_start + 1.0, t_end))
    raw_dur = max(1.0, safe_end - safe_start)
    ratio = target_dur / raw_dur
    if ratio > 1.25:
        speed_factor = 1.18
    elif ratio < 0.72:
        speed_factor = max(0.68, ratio)
    else:
        speed_factor = ratio

    vf = (
        f"trim=start={safe_start:.3f}:end={safe_end:.3f},setpts=PTS-STARTPTS,"
        f"setpts={speed_factor:.4f}*PTS,"
        "scale=1920:1080:flags=lanczos,fps=30,"
        "tpad=stop_mode=clone:stop_duration=30,"
        "format=yuv420p"
    )

    _run(
        [
            FFMPEG,
            "-y",
            "-i",
            str(webm_path),
            "-vf",
            vf,
            "-t",
            f"{target_dur:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-r",
            "30",
            "-an",
            str(out_mp4),
        ]
    )
    actual_v = probe_stream_duration(out_mp4, "video")
    print(f"  -> fitted {out_mp4.name}: raw={raw_dur:.2f}s -> exact={actual_v:.2f}s (target {target_dur:.2f}s)")


def mux_scene_av(video_mp4: Path, audio_mp3: Path, total_dur: float, out_mp4: Path) -> None:
    """Mux video + delayed/padded voiceover audio to exact uniform format."""
    _run(
        [
            FFMPEG,
            "-y",
            "-i",
            str(video_mp4),
            "-i",
            str(audio_mp3),
            "-filter_complex",
            f"[1:a]adelay=350|350,aresample=48000,aformat=channel_layouts=stereo,apad=whole_dur={total_dur:.3f}[aout]",
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-t",
            f"{total_dur:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-r",
            "30",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(out_mp4),
        ]
    )


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="furfund_video_") as tmp:
        work = Path(tmp)
        print(f"=== FurFund Studio Demo Video Production (Live: {LIVE_BASE_URL}) ===")

        # 1. Synthesize all 5 voiceover tracks and measure exact durations
        audio_map = synthesize_audio(work)

        # 2. Build Scene 1 (Cover + Observational EDA chart with crossfade)
        s1_mp3, s1_aud = audio_map["scene1"]
        s1_total = s1_aud + 1.0
        cover_dur = round(s1_total * 0.36, 2)
        eda_dur = round(s1_total - cover_dur + 0.5, 2)  # +0.5s overlap for xfade

        slide_cover = work / "slide_cover.png"
        slide_eda = work / "slide_eda.png"
        build_editorial_slide(
            ASSETS_DIR / "cover_image_16x9.png",
            slide_cover,
            chapter=SCENES[0]["chapter"],
            footer_text=f"Live WebApp: {LIVE_BASE_URL}  ·  Zero-GPU Multimodal Shelter Fundraising",
            full_bleed=True,
        )
        build_editorial_slide(
            ASSETS_DIR / "eda_invisible_pets_and_simpsons_paradox.png",
            slide_eda,
            chapter=SCENES[0]["chapter"],
            banner_title="Empirical Shelter Diagnosis · 14,993 PetFinder.my Listings",
            footer_text=SCENES[0]["callout"],
            full_bleed=False,
        )
        v_cov = work / "s1_cov.mp4"
        v_eda = work / "s1_eda.mp4"
        v_s1 = work / "s1_video.mp4"
        make_still_video(slide_cover, cover_dur, v_cov)
        make_still_video(slide_eda, eda_dur, v_eda)
        _run(
            [
                FFMPEG,
                "-y",
                "-i",
                str(v_cov),
                "-i",
                str(v_eda),
                "-filter_complex",
                (
                    f"[0:v]fps=30,settb=AVTB,setpts=PTS-STARTPTS[v0];"
                    f"[1:v]fps=30,settb=AVTB,setpts=PTS-STARTPTS[v1];"
                    f"[v0][v1]xfade=transition=fade:duration=0.5:offset={cover_dur - 0.5:.3f},format=yuv420p[v]"
                ),
                "-map",
                "[v]",
                "-t",
                f"{s1_total:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "19",
                "-r",
                "30",
                str(v_s1),
            ]
        )
        seg1 = work / "seg1.mp4"
        mux_scene_av(v_s1, s1_mp3, s1_total, seg1)

        # 3. Record live browser scenes 2, 3, 4 on https://petfinder.medai-zjgsu.cn
        seg_files = [seg1]
        for idx, fn in [
            (1, scene2_actions),
            (2, scene3_actions),
            (3, scene4_actions),
        ]:
            sc = SCENES[idx]
            mp3_p, aud_dur = audio_map[sc["id"]]
            tot = aud_dur + 0.95
            webm_p, t_s, t_e = record_scene_browser(work, sc["id"], sc["chapter"], sc["callout"], fn)
            v_fit = work / f"{sc['id']}_fit.mp4"
            fit_browser_clip(webm_p, t_s, t_e, tot, v_fit)
            seg_out = work / f"seg{idx + 1}.mp4"
            mux_scene_av(v_fit, mp3_p, tot, seg_out)
            seg_files.append(seg_out)

        # 4. Scene 5: Live /economics + 6.5s Unit Economics & CTA closing card
        sc5 = SCENES[4]
        s5_mp3, s5_aud = audio_map["scene5"]
        s5_total = s5_aud + 1.35
        cta_dur = 6.5
        econ_browser_dur = max(8.0, s5_total - cta_dur + 0.5)

        webm5, t5_s, t5_e = record_scene_browser(work, sc5["id"], sc5["chapter"], sc5["callout"], scene5_actions)
        v5_live = work / "s5_live.mp4"
        fit_browser_clip(webm5, t5_s, t5_e, econ_browser_dur, v5_live)

        slide_cta = work / "slide_cta.png"
        build_editorial_slide(
            ASSETS_DIR / "unit_economics_and_architecture.png",
            slide_cta,
            chapter="FurFund Studio · Live & Open-Source (MIT)",
            banner_title=f"Try Live Demo: {LIVE_BASE_URL}",
            footer_text="12.396 MB CPU Bundle · $6/mo VPS · 2 RM 25 Gifts Break-Even · Zero GPU",
            full_bleed=False,
        )
        v5_cta = work / "s5_cta.mp4"
        make_still_video(slide_cta, cta_dur, v5_cta)

        v5_full = work / "s5_video.mp4"
        _run(
            [
                FFMPEG,
                "-y",
                "-i",
                str(v5_live),
                "-i",
                str(v5_cta),
                "-filter_complex",
                (
                    f"[0:v]fps=30,settb=AVTB,setpts=PTS-STARTPTS[v0];"
                    f"[1:v]fps=30,settb=AVTB,setpts=PTS-STARTPTS[v1];"
                    f"[v0][v1]xfade=transition=fade:duration=0.5:offset={econ_browser_dur - 0.5:.3f},format=yuv420p[v]"
                ),
                "-map",
                "[v]",
                "-t",
                f"{s5_total:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "19",
                "-r",
                "30",
                str(v5_full),
            ]
        )
        seg5 = work / "seg5.mp4"
        mux_scene_av(v5_full, s5_mp3, s5_total, seg5)
        seg_files.append(seg5)

        # 5. Concatenate all 5 segments with faststart for instant web streaming
        concat_txt = work / "concat.txt"
        concat_txt.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in seg_files) + "\n",
            encoding="utf-8",
        )
        _run(
            [
                FFMPEG,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_txt),
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-movflags",
                "+faststart",
                str(OUT_VIDEO),
            ]
        )

        final_dur = probe_duration(OUT_VIDEO)
        vid_dur = probe_stream_duration(OUT_VIDEO, "video")
        aud_dur = probe_stream_duration(OUT_VIDEO, "audio")
        size_mb = OUT_VIDEO.stat().st_size / (1024 * 1024)
        print(f"=== VIDEO COMPLETE: {OUT_VIDEO} ===")
        print(
            f"    Duration: {final_dur:.2f}s (video={vid_dur:.2f}s, audio={aud_dur:.2f}s) "
            f"| Size: {size_mb:.2f} MB"
        )
        assert final_dur <= 180.0, f"Video exceeds 3:00 Kaggle cap ({final_dur:.2f}s)"
        assert abs(vid_dur - aud_dur) <= 0.35, f"A/V duration mismatch: video={vid_dur:.2f}s vs audio={aud_dur:.2f}s"

        # Extract 7 visual QA frames (including ending CTA card!) into scratch
        qa_dir = Path(os.environ.get("FURFUND_VIDEO_QA_DIR", str(REPO_ROOT / ".local" / "video_qa")))
        qa_dir.mkdir(parents=True, exist_ok=True)
        for old_png in qa_dir.glob("qa_frame_*.png"):
            old_png.unlink()
        for i, frac in enumerate((0.02, 0.11, 0.24, 0.45, 0.72, 0.86, 0.97), start=1):
            ts = round(min(vid_dur - 0.5, final_dur * frac), 2)
            _run(
                [
                    FFMPEG,
                    "-y",
                    "-ss",
                    f"{ts:.2f}",
                    "-i",
                    str(OUT_VIDEO),
                    "-frames:v",
                    "1",
                    str(qa_dir / f"qa_frame_{i}_{int(ts)}s.png"),
                ]
            )
        print(f"    QA frames written to: {qa_dir}")


if __name__ == "__main__":
    main()
