#!/usr/bin/env python3
"""Standalone zero-PyTorch CPU latency, RSS RAM, and bundle-size benchmark updater."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ml.config import DEFAULT_RELEASE_DIR  # noqa: E402
from ml.inference import FurFundInferenceEngine  # noqa: E402


def main() -> int:
    assert "torch" not in sys.modules, "PyTorch must not be imported during CPU serving benchmark."
    engine = FurFundInferenceEngine(DEFAULT_RELEASE_DIR)
    bench = engine.benchmark_cpu(n_iters=50)
    mp = DEFAULT_RELEASE_DIR / "manifest.json"
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    # Compute bundle size including final manifest.json (write once, then finalize exact byte count)
    manifest["cpu_benchmark"] = {**bench, "bundle_mb": 0.0}
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    total_bytes = sum((DEFAULT_RELEASE_DIR / fn).stat().st_size for fn in manifest["files"]) + mp.stat().st_size
    bench["bundle_mb"] = round(total_bytes / (1024 * 1024), 3)
    manifest["cpu_benchmark"] = bench
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(bench))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
