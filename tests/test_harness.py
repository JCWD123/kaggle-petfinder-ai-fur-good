#!/usr/bin/env python3
"""End-to-end tests for Stage-0 preflight, cross-platform gpuq, SwapGuard, record & board."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "src"))

import eval_gate  # noqa: E402
import preflight  # noqa: E402
import record  # noqa: E402
from demo_pipeline import MODELS, make_synthetic_panel  # noqa: E402


class TestPreflight(unittest.TestCase):
    def test_nogo_when_ram_insufficient(self) -> None:
        hw = {
            "os": "Windows",
            "is_wsl": False,
            "cpu": {"model": "test", "logical_cores": 16, "physical_cores": 8},
            "ram": {"total_gb": 32.0, "available_gb": 20.0, "swap_total_gb": 8.0, "source": "mock"},
            "gpus": [{"index": 0, "name": "RTX 4080", "vram_total_gb": 12.0, "vram_free_gb": 11.0, "driver_version": "560"}],
            "disk": {"path": "D:/", "total_gb": 500.0, "free_gb": 49.0, "wsl_virtual_warning": False, "host_drives_gb": {}},
        }
        profile = {
            "project_name": "casmi-60gb",
            "requirements": {
                "min_ram_gb": 43,
                "recommended_ram_gb": 60,
                "min_vram_gb": 16,
                "recommended_vram_gb": 16,
                "min_disk_gb": 175,
                "recommended_disk_gb": 200,
                "requires_gpu": True,
            },
            "workload": {"est_gpu_job_vram_gb": 12, "est_cpu_job_ram_gb": 16, "allow_shared_gpu": False},
        }
        res = preflight.evaluate_feasibility(hw, profile)
        self.assertEqual(res["verdict"], "NO_GO")
        self.assertEqual(res["limits"]["max_gpu_jobs"], 1)

    def test_go_with_scoping(self) -> None:
        hw = {
            "os": "Linux",
            "is_wsl": True,
            "cpu": {"model": "test", "logical_cores": 32, "physical_cores": 16},
            "ram": {"total_gb": 26.0, "available_gb": 22.0, "swap_total_gb": 4.0, "source": "mock"},
            "gpus": [{"index": 0, "name": "RTX 4080", "vram_total_gb": 12.0, "vram_free_gb": 11.5, "driver_version": "560"}],
            "disk": {"path": "/mnt/d", "total_gb": 500.0, "free_gb": 45.0, "wsl_virtual_warning": False, "host_drives_gb": {"D:": 45.0}},
        }
        profile = {
            "project_name": "medium-study",
            "requirements": {
                "min_ram_gb": 16,
                "recommended_ram_gb": 32,
                "min_vram_gb": 8,
                "recommended_vram_gb": 16,
                "min_disk_gb": 20,
                "recommended_disk_gb": 60,
                "requires_gpu": True,
            },
            "workload": {"est_gpu_job_vram_gb": 8, "est_cpu_job_ram_gb": 8, "allow_shared_gpu": False},
        }
        res = preflight.evaluate_feasibility(hw, profile)
        self.assertEqual(res["verdict"], "GO_WITH_SCOPING")
        self.assertEqual(res["limits"]["max_gpu_jobs"], 1)
        self.assertEqual(res["limits"]["recommended_parallel_research_lines"], 2)


class TestSwapGuard(unittest.TestCase):
    def test_honest_passes_and_shortcut_fails(self) -> None:
        panel = make_synthetic_panel(n_queries=100, n_candidates=12, seed=42)
        honest = eval_gate.run_eval_with_swapguard(panel, MODELS["honest"], swapguard_max=0.32)
        shortcut = eval_gate.run_eval_with_swapguard(panel, MODELS["shortcut"], swapguard_max=0.32)
        self.assertTrue(honest["swapguard_pass"])
        self.assertGreater(honest["primary_value"], 0.70)
        self.assertFalse(shortcut["swapguard_pass"])
        self.assertAlmostEqual(shortcut["primary_value"], shortcut["swapguard_value"], places=5)


class TestRecordValidation(unittest.TestCase):
    def test_fail_closed_when_swapguard_fails(self) -> None:
        bad = {
            "id": "2026-12-25_main_bad",
            "date": "2026-12-25",
            "branch": "main",
            "commit": "abc1234",
            "bottleneck": "Test shortcut rejection",
            "command": "python eval/eval_gate.py --demo shortcut",
            "split": "synthetic_120",
            "primary_metric": "mrr@25",
            "primary_value": 0.55,
            "baseline_id": None,
            "delta_vs_baseline": None,
            "swapguard_value": 0.55,
            "swapguard_max": 0.32,
            "swapguard_pass": False,
            "wall_s": 0.2,
            "peak_vram_mb": None,
            "status": "pass",
        }
        errs = record.validate_record(bad, Path("bad.json"))
        self.assertTrue(any("fail-closed" in e for e in errs))

    def test_record_add_and_board_cli(self) -> None:
        exp_dir = ROOT / "experiments"
        before = set(exp_dir.glob("*.json")) if exp_dir.exists() else set()
        try:
            p_add = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "record.py"),
                    "add",
                    "--exp",
                    "unit-smoke",
                    "--bottleneck",
                    "Verify CLI record and board roundtrip",
                    "--command",
                    "python eval/eval_gate.py --demo honest",
                    "--split",
                    "synthetic_120",
                    "--metric",
                    "mrr@25",
                    "--value",
                    "0.69313",
                    "--swapguard",
                    "0.28542",
                    "--swapguard-max",
                    "0.32",
                    "--wall-s",
                    "0.24",
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(p_add.returncode, 0, msg=p_add.stdout + p_add.stderr)
            p_chk = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "record.py"), "check"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(p_chk.returncode, 0, msg=p_chk.stdout + p_chk.stderr)
            p_brd = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "board.py"), "--strict"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(p_brd.returncode, 0, msg=p_brd.stdout + p_brd.stderr)
            self.assertIn("unit-smoke", p_brd.stdout)
            self.assertIn("PASS", p_brd.stdout)
        finally:
            after = set(exp_dir.glob("*.json")) if exp_dir.exists() else set()
            for f in after - before:
                f.unlink(missing_ok=True)


class TestGpuq(unittest.TestCase):
    def test_single_slot_exclusion_and_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = os.environ.copy()
            env["MLQ_STATE_DIR"] = tmp
            gpuq = str(ROOT / "tools" / "gpuq.py")

            # Launch two 1-slot jobs concurrently; second must wait for first.
            p1 = subprocess.Popen(
                [sys.executable, gpuq, "run", "--cpu", "--slots", "1", "--name", "j1", "--timeout", "20", "--", sys.executable, "-c", "import time; time.sleep(1.5)"],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            time.sleep(0.35)
            t0 = time.monotonic()
            p2 = subprocess.run(
                [sys.executable, gpuq, "run", "--cpu", "--slots", "1", "--name", "j2", "--timeout", "20", "--", sys.executable, "-c", "print('ran')"],
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            elapsed = time.monotonic() - t0
            out1, err1 = p1.communicate(timeout=20)
            self.assertEqual(p1.returncode, 0, msg=out1 + err1)
            self.assertEqual(p2.returncode, 0, msg=p2.stdout + p2.stderr)
            self.assertGreaterEqual(elapsed, 0.9, msg="Second job should have queued behind slot 0")
            self.assertIn("queued 'j2'", p2.stdout)

            # Verify timeout enforcement
            p3 = subprocess.run(
                [sys.executable, gpuq, "run", "--cpu", "--slots", "1", "--name", "j3-timeout", "--timeout", "1", "--", sys.executable, "-c", "import time; time.sleep(10)"],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(p3.returncode, 124)

            hist = Path(tmp) / "history.jsonl"
            lines = [json.loads(x) for x in hist.read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual(len(lines), 3)
            self.assertTrue(lines[-1]["timed_out"])


if __name__ == "__main__":
    unittest.main()
