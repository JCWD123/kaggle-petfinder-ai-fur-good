#!/usr/bin/env python3
"""Zero-conflict experiment recorder: one JSON file per experiment, numbers only.

Examples:
  python tools/record.py add --exp demo-honest --bottleneck "Use query-candidate cosine only" \
    --command "python eval/eval_gate.py --demo honest" --split synthetic_120 \
    --metric mrr@25 --value 0.892 --swapguard 0.251 --swapguard-max 0.32 --wall-s 0.4
  python tools/record.py check
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = {
    "id",
    "date",
    "branch",
    "commit",
    "bottleneck",
    "command",
    "split",
    "primary_metric",
    "primary_value",
    "baseline_id",
    "delta_vs_baseline",
    "swapguard_value",
    "swapguard_max",
    "swapguard_pass",
    "wall_s",
    "peak_vram_mb",
    "status",
}
VALID_STATUSES = {"baseline", "pass", "rejected_swapguard", "rejected_regression", "stopped"}


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def git_meta() -> tuple[str, str]:
    root = repo_root()
    branch, commit = "main", "uncommitted"
    try:
        p = subprocess.run(["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True, timeout=5)
        if p.returncode == 0 and p.stdout.strip():
            branch = p.stdout.strip()
    except Exception:
        pass
    try:
        p = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        if p.returncode == 0 and p.stdout.strip():
            commit = p.stdout.strip()
    except Exception:
        pass
    return branch, commit


def slugify(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "-", s.strip()).strip("-").lower()
    return s or "exp"


def validate_record(data: dict[str, Any], path: Path) -> list[str]:
    errs: list[str] = []
    missing = REQUIRED_FIELDS - set(data.keys())
    if missing:
        errs.append(f"{path.name}: missing required fields: {sorted(missing)}")
        return errs
    if not isinstance(data["bottleneck"], str) or not (1 <= len(data["bottleneck"]) <= 180):
        errs.append(f"{path.name}: bottleneck must be a concise 1-180 char string (no prose essays)")
    if data["status"] not in VALID_STATUSES:
        errs.append(f"{path.name}: invalid status '{data['status']}', expected one of {sorted(VALID_STATUSES)}")
    if not isinstance(data["swapguard_pass"], bool):
        errs.append(f"{path.name}: swapguard_pass must be boolean")
    if data["swapguard_pass"] is False and data["status"] == "pass":
        errs.append(f"{path.name}: fail-closed violation — status cannot be 'pass' when swapguard_pass is false")
    if isinstance(data["swapguard_value"], (int, float)) and isinstance(data["swapguard_max"], (int, float)):
        expected_pass = data["swapguard_value"] <= data["swapguard_max"]
        if data["swapguard_pass"] != expected_pass:
            errs.append(f"{path.name}: swapguard_pass={data['swapguard_pass']} disagrees with {data['swapguard_value']} <= {data['swapguard_max']}")
    return errs


def cmd_add(args: argparse.Namespace) -> int:
    branch, commit = git_meta()
    today = args.date or date.today().isoformat()
    exp_slug = slugify(args.exp)
    branch_slug = slugify(branch)
    rec_id = f"{today}_{branch_slug}_{exp_slug}"

    sg_pass = args.swapguard <= args.swapguard_max
    if args.status:
        status = args.status
    elif not sg_pass:
        status = "rejected_swapguard"
    elif args.baseline is None:
        status = "baseline"
    elif args.delta is not None and args.delta <= 0:
        status = "rejected_regression"
    else:
        status = "pass"

    rec = {
        "id": rec_id,
        "date": today,
        "branch": branch,
        "commit": commit,
        "bottleneck": args.bottleneck.strip(),
        "command": args.command.strip(),
        "split": args.split.strip(),
        "primary_metric": args.metric.strip(),
        "primary_value": round(args.value, 5),
        "baseline_id": args.baseline,
        "delta_vs_baseline": round(args.delta, 5) if args.delta is not None else None,
        "swapguard_value": round(args.swapguard, 5),
        "swapguard_max": round(args.swapguard_max, 5),
        "swapguard_pass": sg_pass,
        "wall_s": round(args.wall_s, 2),
        "peak_vram_mb": round(args.vram_mb, 1) if args.vram_mb is not None else None,
        "status": status,
    }

    exp_dir = repo_root() / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)
    out_path = exp_dir / f"{rec_id}.json"
    errs = validate_record(rec, out_path)
    if errs:
        for e in errs:
            print(f"[record] ERROR: {e}", file=sys.stderr)
        return 2
    out_path.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[record] wrote {out_path} (status={status}, swapguard_pass={sg_pass})")
    return 0


def cmd_check(_args: argparse.Namespace) -> int:
    exp_dir = repo_root() / "experiments"
    files = sorted(exp_dir.glob("*.json")) if exp_dir.exists() else []
    all_errs: list[str] = []
    for p in files:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            all_errs.append(f"{p.name}: invalid JSON ({e})")
            continue
        all_errs.extend(validate_record(data, p))
    if all_errs:
        for e in all_errs:
            print(f"[record] FAIL: {e}", file=sys.stderr)
        return 1
    print(f"[record] OK ({len(files)} experiment record(s) validated)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Record and validate per-experiment JSON ledgers.")
    sub = ap.add_subparsers(dest="subcmd", required=True)

    p_add = sub.add_parser("add", help="Write one experiment JSON record")
    p_add.add_argument("--exp", required=True, help="Short experiment slug")
    p_add.add_argument("--bottleneck", required=True, help="<=180 char statement of information bottleneck targeted")
    p_add.add_argument("--command", required=True, help="Exact command run")
    p_add.add_argument("--split", required=True, help="Frozen evaluation split name")
    p_add.add_argument("--metric", required=True, help="Primary metric name, e.g. mrr@25")
    p_add.add_argument("--value", type=float, required=True, help="Measured primary metric value")
    p_add.add_argument("--swapguard", type=float, required=True, help="Measured SwapGuard (permuted) score")
    p_add.add_argument("--swapguard-max", type=float, required=True, help="SwapGuard maximum pass threshold")
    p_add.add_argument("--baseline", default=None, help="Baseline experiment ID")
    p_add.add_argument("--delta", type=float, default=None, help="Delta vs baseline")
    p_add.add_argument("--wall-s", type=float, required=True, help="Wall runtime in seconds")
    p_add.add_argument("--vram-mb", type=float, default=None, help="Peak VRAM in MiB")
    p_add.add_argument("--status", choices=sorted(VALID_STATUSES), default=None)
    p_add.add_argument("--date", default=None, help="Override YYYY-MM-DD")
    p_add.set_defaults(func=cmd_add)

    p_chk = sub.add_parser("check", help="Validate all experiments/*.json")
    p_chk.set_defaults(func=cmd_check)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
