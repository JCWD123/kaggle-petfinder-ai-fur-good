#!/usr/bin/env python3
"""Multi-Competition Kaggle Quota-Aware Research & Submission Scheduler.

Tracks active Kaggle competitions, queries each competition's live UTC daily submission
quota, pending scoring runs, and local hardware/research readiness so multiple
competitions can be interleaved without wasting daily slots or GPU idle time.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_REGISTRY = Path(r"D:\kaggle-data\multi_comp_queue.json")


def utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def next_utc_midnight(now: datetime.datetime) -> datetime.datetime:
    tomorrow = (now + datetime.timedelta(days=1)).date()
    return datetime.datetime(tomorrow.year, tomorrow.month, tomorrow.day, 0, 0, 0, tzinfo=datetime.timezone.utc)


def load_registry(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"competitions": []}
    return json.loads(path.read_text(encoding="utf-8"))


def save_registry(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _api_call(label: str, fn, attempts: int = 8):
    from kaggle.api.kaggle_api_extended import KaggleApi

    last_err = None
    for i in range(1, attempts + 1):
        try:
            api = KaggleApi()
            api.authenticate()
            return fn(api)
        except Exception as e:
            last_err = e
            if i < attempts:
                time.sleep(min(10.0, 2.0 * i))
    raise RuntimeError(f"{label} failed after {attempts} attempts: {last_err}")


def poll_competition(entry: dict[str, Any], now: datetime.datetime) -> dict[str, Any]:
    slug = entry["slug"]
    max_daily = int(entry.get("max_daily_submissions", 5))
    today_utc = now.date()

    subs = _api_call(f"subs:{slug}", lambda a: a.competition_submissions(slug))
    used_today = 0
    pending: list[dict[str, Any]] = []
    latest_sub: dict[str, Any] | None = None
    best_pub: float | None = None

    for s in subs[:25]:
        dt = getattr(s, "date", None)
        if isinstance(dt, datetime.datetime):
            dt_utc = dt.replace(tzinfo=datetime.timezone.utc) if dt.tzinfo is None else dt.astimezone(datetime.timezone.utc)
        else:
            dt_utc = None
        status_str = str(getattr(s, "status", ""))
        pub_raw = str(getattr(s, "public_score", getattr(s, "publicScore", "")) or "")
        err_raw = str(getattr(s, "error_description", getattr(s, "errorDescription", "")) or "")
        ref = str(getattr(s, "ref", ""))

        if dt_utc is not None and dt_utc.date() == today_utc:
            used_today += 1

        if latest_sub is None:
            latest_sub = {
                "ref": ref,
                "status": status_str,
                "public_score": pub_raw,
                "error": err_raw[:120],
                "date_utc": dt_utc.isoformat() if dt_utc else str(dt),
            }

        if "PENDING" in status_str.upper():
            age_min = round((now - dt_utc).total_seconds() / 60.0, 1) if dt_utc else None
            pending.append({"ref": ref, "age_min": age_min, "date_utc": dt_utc.isoformat() if dt_utc else ""})

        try:
            if pub_raw != "":
                val = float(pub_raw)
                if best_pub is None or val > best_pub:
                    best_pub = val
        except ValueError:
            pass

    remaining = max(0, max_daily - used_today)
    reset_at = next_utc_midnight(now)
    reset_in_min = round((reset_at - now).total_seconds() / 60.0, 1)

    if pending:
        action = f"WAIT_SCORING ({len(pending)} pending; est {entry.get('est_scoring_hours', 1)}h)"
    elif remaining > 0:
        action = f"ELIGIBLE_TO_SUBMIT ({remaining}/{max_daily} slots left today UTC)"
    else:
        action = f"QUOTA_EXHAUSTED_WAIT_UTC_RESET ({reset_in_min:.0f} min -> {reset_at.strftime('%Y-%m-%d %H:%M UTC')})"

    return {
        "slug": slug,
        "repo": entry.get("repo", ""),
        "deadline": entry.get("deadline", ""),
        "max_daily_submissions": max_daily,
        "used_today_utc": used_today,
        "remaining_today_utc": remaining,
        "next_reset_utc": reset_at.isoformat(),
        "reset_in_min": reset_in_min,
        "est_scoring_hours": entry.get("est_scoring_hours", 1.0),
        "best_public_score": best_pub,
        "pending_submissions": pending,
        "latest_submission": latest_sub,
        "recommended_action": action,
    }


def cmd_status(args: argparse.Namespace) -> int:
    reg = load_registry(args.registry)
    now = utc_now()
    rows = []
    for entry in reg.get("competitions", []):
        rows.append(poll_competition(entry, now))
    if args.json:
        print(json.dumps({"utc_now": now.isoformat(), "competitions": rows}, indent=2, ensure_ascii=False))
        return 0
    print(f"=== Multi-Competition Kaggle Scheduler | UTC={now.strftime('%Y-%m-%d %H:%M:%S')} ===")
    for r in rows:
        print(
            f"  {r['slug']:26s} | quota={r['used_today_utc']}/{r['max_daily_submissions']} "
            f"(rem={r['remaining_today_utc']}) | best_lb={r['best_public_score']} | {r['recommended_action']}"
        )
        if r["latest_submission"]:
            ls = r["latest_submission"]
            print(f"      latest: ref={ls['ref']} status={ls['status']} pub={ls['public_score']!r} at {ls['date_utc']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-Competition Kaggle Quota-Aware Research Scheduler.")
    ap.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_st = sub.add_parser("status", help="Query live daily quota & pending submissions across competitions")
    p_st.add_argument("--json", action="store_true")
    p_st.set_defaults(func=cmd_status)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
