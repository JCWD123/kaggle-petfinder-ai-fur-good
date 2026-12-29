#!/usr/bin/env python3
"""Aggregate experiments/*.json into a concise, zero-conflict scoreboard."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from record import validate_record  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Print experiment scoreboard from experiments/*.json")
    ap.add_argument("--by-date", action="store_true", help="Sort chronologically instead of by primary metric")
    ap.add_argument("--split", default=None, help="Filter by split name")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if any record fails validation")
    args = ap.parse_args()

    exp_dir = ROOT / "experiments"
    files = sorted(exp_dir.glob("*.json")) if exp_dir.exists() else []
    if not files:
        print("(no experiment records in experiments/*.json yet)")
        return 0

    rows = []
    errors = []
    for p in files:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            errors.append(f"{p.name}: invalid JSON ({e})")
            continue
        errs = validate_record(d, p)
        errors.extend(errs)
        if args.split and d.get("split") != args.split:
            continue
        rows.append(d)

    if args.by_date:
        rows.sort(key=lambda r: (r.get("date", ""), r.get("id", "")))
    else:
        rows.sort(key=lambda r: (not bool(r.get("swapguard_pass")), -float(r.get("primary_value", -1e9))))

    print("| ID | Split | Metric | Value | Delta | SwapGuard | Status | Wall | VRAM | Commit | Bottleneck |")
    print("|---|---|---|---:|---:|---|---|---:|---:|---|---|")
    for r in rows:
        delta = f"{r['delta_vs_baseline']:+.5f}" if r.get("delta_vs_baseline") is not None else "-"
        sg_badge = "PASS" if r.get("swapguard_pass") else "FAIL"
        sg = f"{r.get('swapguard_value', 0):.4f} ({sg_badge})"
        vram = f"{r['peak_vram_mb']:.0f}M" if r.get("peak_vram_mb") is not None else "-"
        print(
            f"| `{r['id']}` | {r['split']} | {r['primary_metric']} | {r['primary_value']:.5f} | {delta} | "
            f"{sg} | {r['status']} | {r['wall_s']:.1f}s | {vram} | `{r['commit']}` | {r['bottleneck']} |"
        )

    if errors:
        print("\nValidation issues:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        if args.strict:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
