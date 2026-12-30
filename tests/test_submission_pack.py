"""Automated validation suite for the FurFund Studio Kaggle submission package."""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import nbformat

REPO_ROOT = Path(__file__).resolve().parent.parent
SUBMISSION_DIR = REPO_ROOT / "submission"
ASSETS_DIR = SUBMISSION_DIR / "assets"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
WRITEUP_PATH = SUBMISSION_DIR / "KAGGLE_WRITEUP.md"
VIDEO_SCRIPT_PATH = SUBMISSION_DIR / "DEMO_VIDEO_SCRIPT.md"
NOTEBOOK_PATH = SUBMISSION_DIR / "furfund_studio_kaggle_notebook.ipynb"
DATA_DIR = Path(os.environ.get("PETFINDER_DATA_DIR", r"D:\kaggle-data\petfinder-ai-fur-good"))
RELEASE_MANIFEST_CANDIDATES = [
    Path(os.environ.get("FURFUND_ARTIFACTS_DIR", "")) / "manifest.json",
    REPO_ROOT / "artifacts" / "release" / "manifest.json",
    Path(r"D:\kaggle-petfinder-ai-fur-good\artifacts\release\manifest.json"),
]


def _load_release_manifest() -> dict | None:
    for p in RELEASE_MANIFEST_CANDIDATES:
        if p and p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def _read_png_dimensions(path: Path) -> tuple[int, int]:
    raw = path.read_bytes()
    if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise AssertionError(f"Invalid PNG signature in {path}")
    width, height = struct.unpack(">II", raw[16:24])
    return int(width), int(height)


def _format_metric(val: float, decimals: int = 5) -> str:
    return f"{float(val):.{decimals}f}"


class TestSubmissionPack(unittest.TestCase):
    def test_writeup_word_count_rubric_and_redteam_hygiene(self) -> None:
        self.assertTrue(WRITEUP_PATH.is_file(), "Missing submission/KAGGLE_WRITEUP.md")
        text = WRITEUP_PATH.read_text(encoding="utf-8")
        word_count = len(text.split())
        self.assertGreaterEqual(word_count, 900, f"Writeup too short ({word_count} words)")
        self.assertLessEqual(word_count, 1500, f"Writeup exceeds 1,500-word Kaggle cap ({word_count} words)")

        for placeholder in (
            "[LIVE_DEMO_URL]",
            "[KAGGLE_NOTEBOOK_URL]",
            "[DEMO_VIDEO_URL]",
            "[GITHUB_REPO_URL]",
        ):
            self.assertNotIn(placeholder, text, f"Unfilled placeholder {placeholder} remains in KAGGLE_WRITEUP.md")

        for final_url in (
            "https://petfinder.medai-zjgsu.cn",
            "https://www.kaggle.com/code/birdinfuture/furfund-studio-petfinder-ai-fur-good",
            "https://petfinder.medai-zjgsu.cn/demo/furfund_studio_demo.mp4",
            "https://github.com/JCWD123/kaggle-petfinder-ai-fur-good",
        ):
            self.assertIn(final_url, text, f"Missing finalized deliverable URL {final_url} in KAGGLE_WRITEUP.md")

        for rubric_heading in (
            "## 1. Problem & Impact / Viability (30%)",
            "## 2. Data Science & Modeling Rigor (30%)",
            "## 3. Functionality, UX & Security Hygiene (20%)",
            "## 4. Operating Cost & Budget Deployment Economics (10%)",
            "## 5. Writeup, Demo Video & Reproducibility (10%)",
        ):
            self.assertIn(rubric_heading, text, f"Missing exact rubric section {rubric_heading}")

        # Verify key red-team disclosures, exact dimensions, multi-tier benchmarks, and licensing
        for required_phrase in (
            "simulated pledges",
            "Stripe Malaysia",
            "1,000 active users",
            "observational disparity",
            "18.46%",
            "64-d",
            "2,905",
            "~2.4 ms",
            "+0.04156",
            "12.387 MB",
            "46.58 ms",
            "281.8 MB",
            "368.8 ms",
            "391.8 MB",
            "MIT-CMU",
            "One-Click Auto-Enhance & Rescore",
            "Uplift Studio",
            "unconstrained",
            "abs(QWK) <= 0.03",
            "21/50",
            "hypothetical `2.5%`",
        ):
            self.assertIn(required_phrase, text, f"Missing required disclosure/fact '{required_phrase}' in KAGGLE_WRITEUP.md")
        self.assertNotIn("|QWK|", text, "Pipe character in |QWK| breaks Markdown table rendering")

    def test_no_discredited_claims_across_deliverables(self) -> None:
        forbidden = [
            re.compile(r"\b128-d\b|\b128-dim\b|\[B,\s*128\]", re.IGNORECASE),
            re.compile(r"sub-2\s*ms", re.IGNORECASE),
            re.compile(r"4[x×]\s+smaller", re.IGNORECASE),
        ]
        for path in (WRITEUP_PATH, VIDEO_SCRIPT_PATH, NOTEBOOK_PATH):
            content = path.read_text(encoding="utf-8")
            for pat in forbidden:
                self.assertIsNone(
                    pat.search(content),
                    f"Discredited claim '{pat.pattern}' found in {path.name}",
                )

    def test_metrics_match_experiments_and_manifest_100_percent(self) -> None:
        exp_fp32 = json.loads(
            (EXPERIMENTS_DIR / "2026-12-30_jcwd123-pf-ml-models_pawpularity-vit-tiny-fp32-innercv.json").read_text(
                encoding="utf-8"
            )
        )
        exp_onnx = json.loads(
            (EXPERIMENTS_DIR / "2026-12-30_jcwd123-pf-ml-models_pawpularity-vit-tiny-onnx-int8.json").read_text(
                encoding="utf-8"
            )
        )
        exp_full = json.loads(
            (EXPERIMENTS_DIR / "2026-12-30_jcwd123-pf-ml-models_triage-full-multimodal-monotone.json").read_text(
                encoding="utf-8"
            )
        )
        exp_imm = json.loads(
            (EXPERIMENTS_DIR / "2026-12-30_jcwd123-pf-ml-models_triage-immutable-baseline.json").read_text(
                encoding="utf-8"
            )
        )

        required_tokens = [
            _format_metric(exp_onnx["primary_value"], 5),
            f"{exp_onnx['secondary_metrics']['mae']:.4f}",
            _format_metric(exp_onnx["secondary_metrics"]["r2"], 5),
            _format_metric(exp_onnx["secondary_metrics"]["pearson_r"], 5),
            _format_metric(exp_onnx["secondary_metrics"]["diag_mean_roc_auc"], 5),
            _format_metric(exp_onnx["swapguard_value"], 5),
            _format_metric(exp_onnx["secondary_metrics"]["swap_rmse"], 5),
            f"{exp_onnx['secondary_metrics']['onnx_size_mb']:.3f}",
            _format_metric(exp_fp32["primary_value"], 5),
            _format_metric(exp_fp32["secondary_metrics"]["pearson_r"], 5),
            _format_metric(exp_fp32["secondary_metrics"]["diag_mean_roc_auc"], 5),
            _format_metric(exp_fp32["swapguard_value"], 5),
            _format_metric(exp_full["primary_value"], 5),
            _format_metric(exp_full["secondary_metrics"]["pr_auc"], 5),
            _format_metric(exp_full["secondary_metrics"]["qwk"], 5),
            _format_metric(exp_full["secondary_metrics"]["brier"], 5),
            _format_metric(exp_full["secondary_metrics"]["ece"], 5),
            _format_metric(exp_full["swapguard_value"], 5),
            _format_metric(exp_full["secondary_metrics"]["swap_qwk"], 5),
            _format_metric(exp_full["secondary_metrics"]["mod_swapped_roc_auc"], 5),
            _format_metric(exp_full["secondary_metrics"]["modifiable_lift_roc_auc"], 5),
            _format_metric(exp_full["secondary_metrics"]["modifiable_lift_roc_ci95"][0], 5),
            _format_metric(exp_full["secondary_metrics"]["modifiable_lift_roc_ci95"][1], 5),
            _format_metric(exp_full["secondary_metrics"]["modifiable_lift_pr_auc"], 5),
            _format_metric(exp_full["secondary_metrics"]["modifiable_lift_pr_ci95"][0], 5),
            _format_metric(exp_full["secondary_metrics"]["modifiable_lift_pr_ci95"][1], 5),
            _format_metric(exp_full["secondary_metrics"]["live_surrogate_roc_auc"], 5),
            _format_metric(exp_full["secondary_metrics"]["live_surrogate_qwk"], 5),
            _format_metric(exp_imm["primary_value"], 5),
            _format_metric(exp_imm["secondary_metrics"]["pr_auc"], 5),
            _format_metric(exp_imm["secondary_metrics"]["qwk"], 5),
            f"{exp_full['secondary_metrics']['bundle_mb']:.3f}",
            f"{exp_full['secondary_metrics']['cpu_p50_ms']:.2f}",
            f"{exp_full['secondary_metrics']['cpu_p95_ms']:.2f}",
            f"{exp_full['secondary_metrics']['rss_ram_mb']:.1f}",
        ]

        manifest = _load_release_manifest()
        if manifest is not None:
            cv = manifest["cv_metrics"]
            bench = manifest["cpu_benchmark"]
            self.assertAlmostEqual(cv["roc_auc"], exp_full["primary_value"], places=5)
            self.assertAlmostEqual(cv["pawpularity_rmse"], exp_onnx["primary_value"], places=5)
            self.assertAlmostEqual(bench["bundle_mb"], exp_full["secondary_metrics"]["bundle_mb"], places=3)
            required_tokens.extend(
                [
                    f"{bench['triage_shap_p50_ms']:.2f}",
                    f"{bench['vision_twin_p50_ms']:.2f}",
                ]
            )

        writeup_text = WRITEUP_PATH.read_text(encoding="utf-8")
        nb_text = NOTEBOOK_PATH.read_text(encoding="utf-8")
        for token in required_tokens:
            self.assertIn(token, writeup_text, f"Verified metric '{token}' missing from KAGGLE_WRITEUP.md")
            self.assertIn(token, nb_text, f"Verified metric '{token}' missing from furfund_studio_kaggle_notebook.ipynb")

    def test_notebook_valid_nbformat_v4_and_python_syntax(self) -> None:
        self.assertTrue(NOTEBOOK_PATH.is_file(), "Missing submission/furfund_studio_kaggle_notebook.ipynb")
        raw = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(raw.get("nbformat"), 4)
        nb = nbformat.reads(NOTEBOOK_PATH.read_text(encoding="utf-8"), as_version=4)
        nbformat.validate(nb)

        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        self.assertGreaterEqual(len(code_cells), 5, "Notebook should contain >= 5 runnable code cells")
        for idx, cell in enumerate(code_cells):
            try:
                ast.parse(cell.source)
            except SyntaxError as exc:
                self.fail(f"SyntaxError in notebook code cell #{idx}: {exc}")

        all_code = "\n".join(c.source for c in code_cells)
        self.assertIn("/kaggle/input/petfinder-ai-fur-good", all_code)
        self.assertIn("/kaggle/input/competitions/petfinder-ai-fur-good/petfinder-pawpularity-score", all_code)
        self.assertIn("FAST_KAGGLE_REPRO", all_code)
        self.assertIn("evaluate_petfinder_oof_inline", all_code)
        self.assertIn("evaluate_pawpularity_oof_inline", all_code)
        self.assertIn("prepare_full_train_stage", all_code)

    def _load_notebook_gate_namespace(self) -> dict:
        nb = nbformat.reads(NOTEBOOK_PATH.read_text(encoding="utf-8"), as_version=4)
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        ns: dict = {}
        exec(compile(code_cells[0].source, "<nb-cell-0>", "exec"), ns)
        return ns

    def test_inline_gates_fail_closed_negative_cases(self) -> None:
        """Negative tests matching eval/eval_gate.py: row drops, out-of-range probs (1.9), single-fold & SHA256."""
        import hashlib
        import numpy as np
        import pandas as pd

        ns = self._load_notebook_gate_namespace()
        verify_rescuer_folds = ns["verify_rescuer_folds"]
        eval_pf = ns["evaluate_petfinder_oof_inline"]
        eval_paw = ns["evaluate_pawpularity_oof_inline"]

        # Exact LF-normalized SHA256 check on frozen fold CSVs
        rescuer_csv = REPO_ROOT / "eval" / "frozen_rescuer_folds.csv"
        paw_csv = REPO_ROOT / "eval" / "frozen_pawpularity_folds.csv"
        self.assertEqual(
            hashlib.sha256(rescuer_csv.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            ns["EXPECTED_RESCUER_FOLDS_LF_SHA256"],
        )
        self.assertEqual(
            hashlib.sha256(paw_csv.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            ns["EXPECTED_PAW_FOLDS_LF_SHA256"],
        )

        folds = pd.read_csv(rescuer_csv)
        paw_folds = pd.read_csv(paw_csv)

        # (d) Single-fold folds_df MUST raise ValueError
        bad_single_fold = folds.copy()
        bad_single_fold["fold"] = 0
        with self.assertRaises(ValueError):
            verify_rescuer_folds(bad_single_fold)

        # Build a valid synthetic 14,993-row PetFinder OOF
        rng = np.random.default_rng(7)
        valid_pf_oof = pd.DataFrame(
            {
                "PetID": folds["PetID"].astype(str),
                "fold": folds["fold"].astype(int),
                "prob_long_stay": rng.uniform(0.05, 0.95, size=len(folds)),
                "pred_speed_class": rng.integers(0, 5, size=len(folds)),
                "prob_long_stay_swapped": rng.uniform(0.05, 0.95, size=len(folds)),
                "pred_speed_class_swapped": rng.integers(0, 5, size=len(folds)),
            }
        )

        # (a) 14,992-row PetFinder OOF MUST raise ValueError
        with self.assertRaises(ValueError):
            eval_pf(valid_pf_oof.iloc[:-1].copy(), folds)

        # (c) prob_long_stay = 1.9 MUST raise ValueError (never silently clipped)
        bad_prob_oof = valid_pf_oof.copy()
        bad_prob_oof.iloc[0, bad_prob_oof.columns.get_loc("prob_long_stay")] = 1.9
        with self.assertRaises(ValueError):
            eval_pf(bad_prob_oof, folds)

        # (b) 9,911-row Pawpularity OOF MUST raise ValueError
        valid_paw_oof = pd.DataFrame(
            {
                "Id": paw_folds["Id"].astype(str),
                "fold": paw_folds["fold"].astype(int),
                "pred_pawpularity": rng.uniform(10.0, 90.0, size=len(paw_folds)),
                "pred_pawpularity_swapped": rng.uniform(10.0, 90.0, size=len(paw_folds)),
            }
        )
        with self.assertRaises(ValueError):
            eval_paw(valid_paw_oof.iloc[:-1].copy(), paw_folds)

    def test_full_train_stage_and_pythonpath_import(self) -> None:
        """Verify prepare_full_train_stage fails when scripts absent, stages cleanly, and imports ml.* in subprocess."""
        ns = self._load_notebook_gate_namespace()
        prep_stage = ns["prepare_full_train_stage"]

        tmp = Path(tempfile.mkdtemp(prefix="test_full_train_stage_"))
        try:
            with self.assertRaises(FileNotFoundError):
                prep_stage(None, tmp, DATA_DIR)

            stage_dir, child_env, stage_ml_work, stage_release = prep_stage(REPO_ROOT, tmp, DATA_DIR)
            self.assertTrue(stage_ml_work.is_dir())
            self.assertTrue(stage_release.is_dir())
            res = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import ml.config, ml.prep_vision_cache; print(ml.config.REPO_ROOT.resolve()); print(ml.config.WORK_DIR.resolve())",
                ],
                cwd=str(stage_dir),
                env=child_env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(res.returncode, 0, f"Child import failed: {res.stderr}")
            lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
            self.assertEqual(Path(lines[-2]).resolve(), stage_dir.resolve())
            self.assertEqual(Path(lines[-1]).resolve(), stage_ml_work.resolve())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_notebook_standalone_clean_kaggle_kernel_execution(self) -> None:
        """Copy ONLY the notebook into an isolated temp dir (zero repo files) and run every cell cleanly."""
        ap_csv = DATA_DIR / "petfinder-adoption-prediction" / "train" / "train.csv"
        if not ap_csv.is_file():
            self.skipTest("PETFINDER_DATA_DIR dataset not present on host.")

        tmp = Path(tempfile.mkdtemp(prefix="test_clean_kaggle_nb_"))
        try:
            iso_nb = tmp / "furfund_studio_kaggle_notebook.ipynb"
            shutil.copy2(NOTEBOOK_PATH, iso_nb)
            runner = (
                "import matplotlib, nbformat; matplotlib.use('Agg'); "
                f"nb = nbformat.read(r'{iso_nb}', as_version=4); ns = {{}}; "
                "[exec(compile(c.source, f'<cell-{i}>', 'exec'), ns) "
                "for i, c in enumerate(nb.cells) if c.cell_type == 'code']; "
                "print('ISOLATED_KAGGLE_PASS')"
            )
            clean_env = {
                "PATH": os.environ.get("PATH", ""),
                "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
                "TEMP": str(tmp),
                "TMP": str(tmp),
                "PETFINDER_DATA_DIR": str(DATA_DIR),
                "FURFUND_NB_MODE": "fast_repro",
            }
            res = subprocess.run(
                [sys.executable, "-c", runner],
                cwd=str(tmp),
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=240,
            )
            self.assertEqual(
                res.returncode,
                0,
                f"Isolated clean-Kaggle notebook run failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout[-1500:]}\nSTDERR:\n{res.stderr[-1500:]}",
            )
            self.assertIn("ISOLATED_KAGGLE_PASS", res.stdout)
            self.assertIn("SwapGuard PASS", res.stdout)
            self.assertIn("CounterfactualGuard PASS", res.stdout)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_demo_video_script_tight_timing_and_labels(self) -> None:
        self.assertTrue(VIDEO_SCRIPT_PATH.is_file(), "Missing submission/DEMO_VIDEO_SCRIPT.md")
        text = VIDEO_SCRIPT_PATH.read_text(encoding="utf-8")
        spoken = " ".join(
            line.lstrip("> ").strip().strip('"')
            for line in text.splitlines()
            if line.strip().startswith('> "')
        )
        spoken_words = len(spoken.split())
        self.assertGreaterEqual(spoken_words, 160, f"Narration unexpectedly short ({spoken_words} words)")
        self.assertLessEqual(spoken_words, 240, f"Narration exceeds 240-word cap ({spoken_words} words)")

        for required in (
            "One-Click Auto-Enhance & Rescore",
            "Uplift Studio",
            "seven or more photos",
            "35%",
            "45%+",
            "elevated- or high-risk",
            "64-d",
            "0.77077",
            "12.396",
            "46.58 ms",
            "281.8 MB",
            "simulated",
        ):
            self.assertIn(required, text, f"Missing required fact/label '{required}' in DEMO_VIDEO_SCRIPT.md")

    def test_zero_secrets_and_zero_live_petfinder_scraping(self) -> None:
        secret_patterns = [
            re.compile(r"sk-[A-Za-z0-9]{20,}"),
            re.compile(r"AIza[0-9A-Za-z\-_]{25,}"),
            re.compile(r"ghp_[A-Za-z0-9]{20,}"),
            re.compile(r"KGAT_[A-Za-z0-9]{10,}"),
            re.compile(r"KAGGLE_KEY\s*=\s*['\"][A-Za-z0-9]{16,}['\"]"),
        ]
        scrape_patterns = [
            re.compile(r"https?://(?:www\.)?petfinder\.my", re.IGNORECASE),
            re.compile(r"\bBeautifulSoup\b|\bscrapy\b", re.IGNORECASE),
        ]

        text_exts = {".md", ".py", ".ipynb", ".json", ".txt"}
        for path in SUBMISSION_DIR.rglob("*"):
            if path.is_file() and path.suffix.lower() in text_exts:
                content = path.read_text(encoding="utf-8")
                for pat in secret_patterns:
                    self.assertIsNone(
                        pat.search(content),
                        f"Potential hardcoded secret matched {pat.pattern} in {path}",
                    )
                for pat in scrape_patterns:
                    self.assertIsNone(
                        pat.search(content),
                        f"Prohibited live petfinder.my URL or scraping call matched {pat.pattern} in {path}",
                    )

    def test_required_png_assets_exist_and_valid(self) -> None:
        expected_charts = [
            "eda_invisible_pets_and_simpsons_paradox.png",
            "ml_oof_lift_calibration_and_monotone.png",
            "unit_economics_and_architecture.png",
        ]
        expected_ui = [
            "01_shelter_triage.png",
            "02_uplift_photo_studio.png",
            "03_donate_glowup_twins.png",
            "04_ml_rigor_economics.png",
        ]
        for fname in expected_charts:
            p = ASSETS_DIR / fname
            self.assertTrue(p.is_file(), f"Missing chart {p}")
            self.assertGreater(p.stat().st_size, 50_000, f"Chart unexpectedly small: {p}")
            w, h = _read_png_dimensions(p)
            self.assertGreaterEqual(w, 1800, f"Chart width too small ({w}px): {p}")
            self.assertGreaterEqual(h, 800, f"Chart height too small ({h}px): {p}")

        for fname in expected_ui:
            p = ASSETS_DIR / fname
            self.assertTrue(p.is_file(), f"Missing WebApp screenshot {p}")
            self.assertGreater(p.stat().st_size, 50_000, f"Screenshot unexpectedly small: {p}")
            w, h = _read_png_dimensions(p)
            self.assertEqual((w, h), (1440, 900), f"Expected 1440x900 screenshot for {p}, got {w}x{h}")

        cover = ASSETS_DIR / "cover_image_16x9.png"
        self.assertTrue(cover.is_file(), f"Missing cover image {cover}")
        self.assertGreater(cover.stat().st_size, 50_000, f"Cover image unexpectedly small: {cover}")
        cw, ch = _read_png_dimensions(cover)
        self.assertEqual((cw, ch), (1600, 900), f"Expected 1600x900 cover image, got {cw}x{ch}")


if __name__ == "__main__":
    unittest.main()
