#!/usr/bin/env python3
"""Build the clean, reproducible Kaggle Notebook for PetFinder.my — AI Fur Good.

Writes: submission/furfund_studio_kaggle_notebook.ipynb (nbformat v4)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_NB = REPO_ROOT / "submission" / "furfund_studio_kaggle_notebook.ipynb"


def build_cells() -> list:
    cells = []

    # 1. Title & Overview
    cells.append(
        new_markdown_cell(
            """# FurFund Studio — End-to-End Reproducible ML Pipeline
**PetFinder.my — AI Fur Good Hackathon (`petfinder-ai-fur-good`)**

This notebook reproduces the full data science, dual-dataset ML training, anti-shortcut verification, counterfactual monotonicity audit, and CPU unit-economics benchmark behind **FurFund Studio** — a zero-GPU, single-process online fundraising workbench for Malaysian animal shelters and rescuers.

### Verified Release Metrics (`furfund-ml-v1.1`, All 5 Fail-Closed Gates `PASS`)
| Component | Validation Split | Headline Metrics | Anti-Shortcut Gate |
| :--- | :--- | :--- | :--- |
| **Model #2: Multi-Task ViT-Tiny (`Apache-2.0`, 5.901 MB INT8 ONNX)** | Frozen 5-fold Pawpularity SKF (`9,912` images, 12% inner-val checkpoint selection, `B=1` parity `0.00000000`) | **RMSE `18.82208`**, MAE `13.9838`, R² `0.16443`, Pearson `r = 0.43576`, 12-diag mean ROC-AUC **`0.87044`** *(FP32 ref: RMSE `18.63939`, `r = 0.44338`, diag AUC `0.87387`, SwapGuard `r = 0.00381`)* | SwapGuard **PASS** (`r = 0.00453`, `swap_rmse = 23.72443`) |
| **Model #1: 87-Feat Monotone Multimodal LightGBM** | Frozen 5-fold `RescuerID` StratifiedGroupKFold (`14,993` pets, `5,595` rescuers, `0` leaked rescuers) | **ROC-AUC `0.77077`**, PR-AUC **`0.55879`**, QWK **`0.40331`**, Brier **`0.16349`**, ECE **`0.00905`** | SwapGuard **PASS** (`swap_roc_auc = 0.50668`, `swap_qwk = 0.01535`) |
| **Immutable-Only 23-Feat Baseline** | Same frozen 5-fold `RescuerID` SGKF | ROC-AUC `0.73352`, PR-AUC `0.50721`, QWK `0.36174` | SwapGuard **PASS** (`0.51111`) |
| **Modifiable Listing Lift (Full − Immutable)** | `RescuerID`-clustered paired bootstrap | **`+0.03724` ROC-AUC** (95% CI `[+0.02639, +0.04631]`), **`+0.05158` PR-AUC** (95% CI `[+0.03508, +0.06739]`) | CounterfactualGuard **PASS** (`mod_swapped_roc_auc = 0.66258 <= 0.73352 + 0.005`) |
| **Live Sentiment Surrogate Parity** | Same frozen 5-fold `RescuerID` SGKF (zero Google NLP JSON at inference) | ROC-AUC **`0.76962`**, QWK **`0.40230`** | Matches offline parity within `-0.00115` AUC |
| **CPU Serving & Budget Hosting** | Zero-PyTorch single-process FastAPI + ONNX Runtime + LightGBM | **12.396 MB** bundle (7 SHA256 files), **26.77 ms p50** / **31.61 ms p95**, **226.5 MB RSS** | **$6/mo** 1 GiB CPU VPS (`RM 26.70/mo`, `$0.00/req`, **2-gift break-even**) |

> **Reproducibility Toggle**: Set `FAST_KAGGLE_REPRO = True` (default) to run full EDA, frozen-fold leakage checks, `eval_gate` replay, TreeSHAP + monotone counterfactual verification, and CPU serving benchmarks in **under 60 seconds on CPU**. Set `FAST_KAGGLE_REPRO = False` on a Kaggle T4/P100 GPU to retrain all 5 folds of `WinKawaks/vit-tiny-patch16-224` + INT8 ONNX export + 87-feature LightGBM from scratch.
"""
        )
    )

    # 2. Environment & Auto-Path Resolution
    cells.append(
        new_code_cell(
            """import hashlib
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Reproducibility toggle:
#   True  -> Fast CPU verification (<60s): full EDA, frozen fold audits, OOF gate replay / fast CV, TreeSHAP, economics
#   False -> Full GPU/CPU retraining from scratch (requires Kaggle T4/P100 GPU for 5-fold ViT-Tiny)
FAST_KAGGLE_REPRO = os.environ.get("FAST_KAGGLE_REPRO", "1").strip().lower() not in ("0", "false", "no")


def resolve_paths() -> dict[str, Path | None]:
    \"\"\"Auto-detect Kaggle competition input mounts with seamless local workstation fallback.\"\"\"
    cwd = Path.cwd().resolve()
    repo_candidates = [cwd, cwd.parent, Path(r"D:\\kaggle-petfinder-ai-fur-good")]
    repo_root = next((p for p in repo_candidates if (p / "eval" / "eval_gate.py").exists()), cwd)

    # Adoption Prediction dataset candidates (Kaggle standard + local read-only store)
    env_data = Path(os.environ.get("PETFINDER_DATA_DIR", r"D:\\kaggle-data\\petfinder-ai-fur-good"))
    ap_candidates = [
        Path("/kaggle/input/petfinder-ai-fur-good/petfinder-adoption-prediction"),
        Path("/kaggle/input/competitions/petfinder-ai-fur-good/petfinder-adoption-prediction"),
        Path("/kaggle/input/petfinder-ai-fur-good"),
        Path("/kaggle/input/competitions/petfinder-ai-fur-good"),
        Path("/kaggle/input/petfinder-adoption-prediction"),
        env_data / "petfinder-adoption-prediction",
        env_data,
    ]
    ap_dir = next((p for p in ap_candidates if (p / "train" / "train.csv").exists() or (p / "train.csv").exists()), None)

    paw_candidates = [
        Path("/kaggle/input/petfinder-pawpularity-score"),
        Path("/kaggle/input/competitions/petfinder-pawpularity-score"),
        Path("/kaggle/input/petfinder-ai-fur-good/petfinder-pawpularity-score"),
        env_data / "petfinder-pawpularity-score",
    ]
    paw_dir = next((p for p in paw_candidates if (p / "train.csv").exists()), None)

    release_candidates = [
        Path(os.environ.get("FURFUND_ARTIFACTS_DIR", "")),
        repo_root / "artifacts" / "release",
        Path(r"D:\\kaggle-petfinder-ai-fur-good\\artifacts\\release"),
    ]
    release_dir = next((p for p in release_candidates if p and (p / "manifest.json").exists()), None)

    work_candidates = [
        Path(os.environ.get("FURFUND_ML_WORK_DIR", "")),
        repo_root / ".local" / "ml_work",
        Path(r"D:\\kaggle-petfinder-ai-fur-good\\.local\\ml_work"),
    ]
    ml_work_dir = next((p for p in work_candidates if p and (p / "oof_full.parquet").exists()), None)

    return {
        "repo_root": repo_root,
        "ap_dir": ap_dir,
        "paw_dir": paw_dir,
        "release_dir": release_dir,
        "ml_work_dir": ml_work_dir,
    }


PATHS = resolve_paths()
for k, v in PATHS.items():
    print(f"{k:>12}: {v}")
assert PATHS["ap_dir"] is not None, "PetFinder Adoption Prediction dataset not found. Set PETFINDER_DATA_DIR or mount Kaggle input."
"""
        )
    )

    # 3. Section 1 Markdown: Dual-Dataset EDA & Simpson's Paradox
    cells.append(
        new_markdown_cell(
            """## 1. Dual-Dataset EDA: Invisible Pet Funding Gap & Age–Sterilization Simpson's Paradox
Before training a single model, we inspect the real `petfinder-adoption-prediction` catalog (`14,993` listings across `5,595` rescuers) to uncover:
1. **The Photo Count Lever (`3.6×` drop)**: Pets with `0` photos suffer a **`62.46%`** 100+ day long-stay rate (`AdoptionSpeed == 4`), compared to **`17.43%`** for listings with `7+` photos.
2. **High-Risk "Invisible" Cohorts**: Adult/adolescent pets (`42.61%–42.82%`), injured animals (`35.55%–41.18%`), large litters (`37.92%`), and mixed-breed dogs (`34.22%`) remain funded last despite carrying the steepest shelter boarding costs.
3. **Age–Sterilization Simpson's Paradox**: Globally, `Sterilized == Yes` listings show a `41.63%` long-stay rate vs. `21.40%` for `Sterilized == No` — a naive `+20.2 pp` gap caused by **age confounding** (`mean Age = 22.5m` vs. `6.0m`, dominated by 0–3m puppies/kittens!). Counterfactual simulations must therefore **lock all 23 immutable biological/clinical traits** and perturb **only explicitly modifiable listing & visual levers**.
"""
        )
    )

    # 4. EDA Code Cell
    cells.append(
        new_code_cell(
            """ap_dir = PATHS["ap_dir"]
train_csv = (ap_dir / "train" / "train.csv") if (ap_dir / "train" / "train.csv").exists() else (ap_dir / "train.csv")
df = pd.read_csv(train_csv)
df["is_long_stay"] = (df["AdoptionSpeed"] == 4).astype(int)

print(f"Adoption catalog: {len(df):,} pets | {df['RescuerID'].nunique():,} unique rescuers | long-stay rate = {df['is_long_stay'].mean()*100:.2f}%")

# 1A. PhotoAmt 3.6x drop table
photo_bins = [
    ("0 photos", df["PhotoAmt"] == 0),
    ("1 photo", df["PhotoAmt"] == 1),
    ("2-3 photos", df["PhotoAmt"].between(2, 3)),
    ("4-6 photos", df["PhotoAmt"].between(4, 6)),
    ("7+ photos", df["PhotoAmt"] >= 7),
]
photo_summary = pd.DataFrame(
    [
        {"Photo Bucket": lbl, "Pets": int(m.sum()), "Long-Stay Rate (%)": round(df.loc[m, "is_long_stay"].mean() * 100.0, 2)}
        for lbl, m in photo_bins
    ]
)
print("\\n--- PhotoAmt vs. Long-Stay Risk (3.6x drop: 62.46% -> 17.43%) ---")
print(photo_summary.to_string(index=False))

# 1B. Invisible pet cohorts
cohorts = [
    ("Adult (13-36m)", df["Age"].between(13, 36)),
    ("Adolescent (7-12m)", df["Age"].between(7, 12)),
    ("Serious Injury (Health=3)", df["Health"] == 3),
    ("Large Litter (Quantity>=5)", df["Quantity"] >= 5),
    ("Minor Injury (Health=2)", df["Health"] == 2),
    ("Mixed-Breed Dog (Breed1=307)", (df["Type"] == 1) & (df["Breed1"] == 307)),
    ("Overall Catalog", pd.Series(True, index=df.index)),
]
cohort_df = pd.DataFrame(
    [
        {"Cohort": lbl, "Pets": int(m.sum()), "Long-Stay Rate (%)": round(df.loc[m, "is_long_stay"].mean() * 100.0, 2)}
        for lbl, m in cohorts
    ]
)
print("\\n--- High-Risk Invisible Pet Cohorts ---")
print(cohort_df.to_string(index=False))

# 1C. Age-Sterilization Simpson's Paradox proof
df["age_grp"] = pd.cut(df["Age"], bins=[-1, 3, 6, 12, 36, 999], labels=["0-3m", "4-6m", "7-12m", "13-36m", "37m+"])
raw_steril = (
    df.groupby("Sterilized")
    .agg(pets=("is_long_stay", "size"), mean_age_mo=("Age", "mean"), long_stay_pct=("is_long_stay", lambda s: s.mean() * 100.0))
    .round(2)
)
raw_steril.index = raw_steril.index.map({1: "1: Yes (Sterilized)", 2: "2: No", 3: "3: Not Sure"})
print("\\n--- Raw Sterilization Confounding (Age-Driven Simpson's Paradox) ---")
print(raw_steril)

strat = (df.pivot_table(index="age_grp", columns="Sterilized", values="is_long_stay", aggfunc="mean", observed=False) * 100.0).round(2)
strat.columns = ["Yes (%)", "No (%)", "NotSure (%)"]
print("\\n--- Age-Stratified Long-Stay Rate (%) by Sterilization Status ---")
print(strat)

# Quick editorial EDA visualization
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), facecolor="#FAF7F2")
axes[0].bar(photo_summary["Photo Bucket"], photo_summary["Long-Stay Rate (%)"], color=["#B83227", "#C85A32", "#C97A16", "#4F8A6E", "#1F6F54"])
axes[0].set_title("PhotoAmt Lever: 62.46% -> 17.43% (3.6x Drop)", fontweight="bold")
axes[0].set_ylabel("Long-Stay Rate (%)")
axes[0].grid(axis="y", linestyle="--", alpha=0.5)

x = np.arange(len(strat))
w = 0.26
axes[1].bar(x - w, strat["No (%)"], width=w, color="#1F6F54", label="Not Sterilized (mean 6.0m)")
axes[1].bar(x, strat["Yes (%)"], width=w, color="#C85A32", label="Sterilized (mean 22.5m)")
axes[1].bar(x + w, strat["NotSure (%)"], width=w, color="#B83227", label="Not Sure (mean 14.9m)")
axes[1].set_xticks(x)
axes[1].set_xticklabels(strat.index)
axes[1].set_title("Age-Stratified Sterilization Rates (Causal Guard)", fontweight="bold")
axes[1].set_ylabel("Long-Stay Rate (%)")
axes[1].legend(fontsize=8)
axes[1].grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
plt.close(fig)
"""
        )
    )

    # 5. Section 2: Frozen Splits & Leakage Audit
    cells.append(
        new_markdown_cell(
            """## 2. Frozen Zero-Leakage Validation Splits (RescuerID GroupKFold + Pawpularity SKF)
Random row-level CV leaks shelter/rescuer writing styles, camera setups, and batch posting habits across train and validation folds. We enforce:
1. **Model #1 (`eval/frozen_rescuer_folds.csv`)**: Frozen 5-fold `StratifiedGroupKFold` grouped strictly by `RescuerID` (`14,993` pets, `5,595` rescuers, **`0` overlapping rescuers** across folds; SHA256 `9b3038c6c9d4ab33...`).
2. **Model #2 (`eval/frozen_pawpularity_folds.csv`)**: Frozen 5-fold `StratifiedKFold` over decile-binned `Pawpularity` (`9,912` images; SHA256 `912c799e76332b2f...`), with an internal **12% stratified inner-validation split** for checkpoint selection so the outer validation fold is never peeked during training.
"""
        )
    )

    # 6. Frozen Splits Code Cell
    cells.append(
        new_code_cell(
            """from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


EXPECTED_RESCUER_SHA256 = "9b3038c6c9d4ab331bb2b3cba92efec7f6d1820197f49253e33be5b46144f90f"
EXPECTED_PAW_SHA256 = "912c799e76332b2f8955bed3e67a107b4ff936be84343a87be6e21daffa6fe87"

frozen_rescuer_path = PATHS["repo_root"] / "eval" / "frozen_rescuer_folds.csv"
if frozen_rescuer_path.exists():
    rescuer_folds = pd.read_csv(frozen_rescuer_path)
    actual_sha = sha256_file(frozen_rescuer_path)
    assert actual_sha == EXPECTED_RESCUER_SHA256, f"Rescuer fold SHA mismatch: {actual_sha}"
    print(f"[PASS] Loaded frozen_rescuer_folds.csv | SHA256={actual_sha[:16]}...")
else:
    # Standalone Kaggle fallback: regenerate deterministic 5-fold StratifiedGroupKFold by RescuerID
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026)
    rescuer_folds = df[["PetID", "RescuerID", "AdoptionSpeed", "is_long_stay"]].copy()
    rescuer_folds["fold"] = -1
    for fold_idx, (_, va_idx) in enumerate(sgkf.split(df, df["AdoptionSpeed"], groups=df["RescuerID"])):
        rescuer_folds.iloc[va_idx, rescuer_folds.columns.get_loc("fold")] = fold_idx
    print("[INFO] Generated standalone 5-fold RescuerID StratifiedGroupKFold")

# Strict zero-rescuer-overlap assertion
overlap = rescuer_folds.groupby("RescuerID")["fold"].nunique()
leaked_rescuers = int((overlap > 1).sum())
assert leaked_rescuers == 0, f"RescuerID leakage detected: {leaked_rescuers}"
print(
    f"[PASS] RescuerID Leakage Audit: {len(rescuer_folds):,} pets | "
    f"{rescuer_folds['RescuerID'].nunique():,} rescuers | leaked_rescuers={leaked_rescuers}"
)

frozen_paw_path = PATHS["repo_root"] / "eval" / "frozen_pawpularity_folds.csv"
if frozen_paw_path.exists():
    paw_folds = pd.read_csv(frozen_paw_path)
    paw_sha = sha256_file(frozen_paw_path)
    assert paw_sha == EXPECTED_PAW_SHA256, f"Pawpularity fold SHA mismatch: {paw_sha}"
    print(f"[PASS] Loaded frozen_pawpularity_folds.csv ({len(paw_folds):,} images) | SHA256={paw_sha[:16]}...")
elif PATHS["paw_dir"] is not None:
    paw_df = pd.read_csv(PATHS["paw_dir"] / "train.csv")
    bins = pd.qcut(paw_df["Pawpularity"], q=10, labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    paw_folds = paw_df.copy()
    paw_folds["fold"] = -1
    for fold_idx, (_, va_idx) in enumerate(skf.split(paw_df, bins)):
        paw_folds.iloc[va_idx, paw_folds.columns.get_loc("fold")] = fold_idx
    print(f"[INFO] Generated standalone 5-fold Pawpularity SKF ({len(paw_folds):,} images)")
"""
        )
    )

    # 7. Section 3: Model #2 (ViT-Tiny Apache-2.0 -> INT8 ONNX)
    cells.append(
        new_markdown_cell(
            """## 3. Model #2: Multi-Task ViT-Tiny (`Apache-2.0`) -> `5.901 MB` INT8 ONNX Vision Scorer
We fine-tune `WinKawaks/vit-tiny-patch16-224` (`Apache-2.0`) on `petfinder-pawpularity-score` (`9,912` shelter photos) with a shared multi-task head producing:
1. **`pawpularity`** (`[B, 1]`): continuous visual appeal score (`0–100`)
2. **`diagnostics_logits`** (`[B, 12]`): 12 actionable photo diagnostics (`Subject Focus`, `Eyes`, `Face`, `Near`, `Action`, `Accessory`, `Group`, `Collage`, `Human`, `Occlusion`, `Info`, `Blur`)
3. **`embedding`** (`[B, 128]`): L2-normalized visual embedding for sub-2ms cosine **Shelter Twin** matching in *Glow-Up for Charity*.

**Zero Outer-Fold Peeking & Quantization Rigor**:
- Each outer fold selects its best epoch strictly on an internal **12% stratified inner-validation split**.
- Post-training dynamic INT8 quantization (`QUInt8`) shrinks the ONNX model to **`5.901 MB`** (`15.95 ms` standalone CPU p50) with only `+0.18269` RMSE quantization delta (`18.63939` FP32 -> `18.82208` INT8 ONNX) and **`0.00000000`** max `B=1` normal-vs-SwapGuard arm parity diff.
"""
        )
    )

    # 8. Model #2 Code Cell (eval_gate replay + full-train toggle)
    cells.append(
        new_code_cell(
            """if str(PATHS["repo_root"] / "eval") not in sys.path:
    sys.path.insert(0, str(PATHS["repo_root"] / "eval"))
import eval_gate

if not FAST_KAGGLE_REPRO:
    # Full GPU reproduction path (intended for Kaggle T4/P100 GPU or local RTX 4080)
    import subprocess
    print("[FULL TRAIN] Launching 5-fold ViT-Tiny FP32 training + INT8 ONNX export...")
    subprocess.run(
        [sys.executable, str(PATHS["repo_root"] / "src/ml/train_pawpularity.py"), "--epochs", "6", "--batch-size", "64", "--backbone-lr", "4e-5", "--head-lr", "6e-4"],
        check=True,
    )
    subprocess.run([sys.executable, str(PATHS["repo_root"] / "src/ml/export_vision_and_extract.py")], check=True)

ml_work = PATHS["ml_work_dir"]
if ml_work is not None and (ml_work / "oof_pawpularity_onnx.parquet").exists():
    oof_paw_onnx = pd.read_parquet(ml_work / "oof_pawpularity_onnx.parquet")
    oof_paw_pt = pd.read_parquet(ml_work / "oof_pawpularity_pytorch.parquet")

    res_onnx = eval_gate.evaluate_pawpularity_oof(oof_paw_onnx, folds_df=paw_folds)
    res_pt = eval_gate.evaluate_pawpularity_oof(oof_paw_pt, folds_df=paw_folds)

    assert res_onnx["all_gates_pass"] is True
    assert res_pt["all_gates_pass"] is True

    m_ox, g_ox = res_onnx["metrics"], res_onnx["gate2_swapguard"]
    m_pt, g_pt = res_pt["metrics"], res_pt["gate2_swapguard"]
    print(
        f"[Model #2 INT8 ONNX OOF] RMSE={m_ox['rmse']:.5f} | MAE={m_ox['mae']:.4f} | R2={m_ox['r2']:.5f} | "
        f"r={m_ox['pearson_r']:.5f} | 12-diag AUC={m_ox['diag_mean_roc_auc']:.5f} | "
        f"SwapGuard PASS (r={g_ox['swap_pearson_r']:.5f}, swap_rmse={g_ox['swap_rmse']:.5f})"
    )
    print(
        f"[Model #2 FP32 Ref OOF]  RMSE={m_pt['rmse']:.5f} | r={m_pt['pearson_r']:.5f} | "
        f"12-diag AUC={m_pt['diag_mean_roc_auc']:.5f} | SwapGuard PASS (r={g_pt['swap_pearson_r']:.5f})"
    )
    diag_tbl = pd.DataFrame(
        [{"Diagnostic": k, "INT8 ONNX ROC-AUC": v, "FP32 Ref ROC-AUC": m_pt["diag_roc_auc"][k]} for k, v in m_ox["diag_roc_auc"].items()]
    ).sort_values("INT8 ONNX ROC-AUC", ascending=False)
    print("\\n--- 12-Diagnostic Photo Clinic OOF ROC-AUC ---")
    print(diag_tbl.to_string(index=False))
else:
    print("[INFO] Precomputed Pawpularity OOF parquets not present; set FAST_KAGGLE_REPRO=False on GPU to train 5-fold ViT-Tiny.")
"""
        )
    )

    # 9. Section 4: Model #1 (87-Feature Monotone Multimodal LightGBM + 3-Gate Audit + TreeSHAP)
    cells.append(
        new_markdown_cell(
            """## 4. Model #1: 87-Feature Monotone Multimodal LightGBM, TreeSHAP & 3-Gate Fail-Closed Audit
Model #1 fuses:
- **23 Immutable Pet Traits** (`Type`, `Age`, `Breed`, `Gender`, `Color`, `MaturitySize`, `FurLength`, `Health`, `Quantity`, `State`, confirmed clinical status)
- **64 Modifiable Listing & Visual Levers**: `PhotoAmt`, pure-JSON TF-IDF + 24-dim SVD text features, bilingual EN/BM medical/personality/CTA cues, live sentiment surrogate (zero Google NLP JSON at serving), plus the 13 ONNX vision outputs & 6 OpenCV image-quality metrics (`sharpness`, `brightness`, `contrast`, `saturation`, `aspect_ratio`, `edge_density`).
- **15 Domain Monotonic Constraints** (e.g., `PhotoAmt: -1`, `pawpularity_score: -1`, `photo_blur_prob: +1`, `medical_info_unknown_count: +1`) ensuring every counterfactual uplift slider in FurFund Studio is strictly monotone with zero paradox inversions.
- **Platt Probability Calibration** fitted strictly on inner rescuer-grouped folds (`ECE = 0.00905`, `Brier = 0.16349`).
"""
        )
    )

    # 10. Model #1 Code Cell: Full 3-gate eval_gate replay + Live Deployed TreeSHAP & Monotone Sweep
    cells.append(
        new_code_cell(
            """import lightgbm as lgb

if not FAST_KAGGLE_REPRO:
    import subprocess
    print("[FULL TRAIN] Running 5-fold RescuerID LightGBM (immutable + full multimodal + release export)...")
    subprocess.run([sys.executable, str(PATHS["repo_root"] / "src/ml/train_triage.py"), "--mode", "all"], check=True)

if ml_work is not None and (ml_work / "oof_full.parquet").exists() and (ml_work / "oof_immutable.parquet").exists():
    oof_full = pd.read_parquet(ml_work / "oof_full.parquet")
    oof_imm = pd.read_parquet(ml_work / "oof_immutable.parquet")

    gate_res = eval_gate.evaluate_petfinder_oof(oof_full, folds_df=rescuer_folds, immutable_oof_df=oof_imm)
    assert gate_res["all_gates_pass"] is True, "Fail-closed eval_gate failed!"

    m = gate_res["metrics"]
    g2 = gate_res["gate2_swapguard"]
    g3 = gate_res["gate3_counterfactual_guard"]
    print(
        f"[Model #1 Full 87-Feat OOF] ROC-AUC={m['roc_auc']:.5f} | PR-AUC={m['pr_auc']:.5f} | "
        f"QWK={m['qwk']:.5f} | Brier={m['brier']:.5f} | ECE={m['ece']:.5f}"
    )
    print(
        f"[Immutable 23-Feat Base]    ROC-AUC={g3['immutable_roc_auc']:.5f} | "
        f"PR-AUC={g3['immutable_pr_auc']:.5f} | QWK={g3['immutable_qwk']:.5f}"
    )
    print(
        f"[Modifiable Lift]           +{g3['modifiable_lift_roc_auc']:.5f} ROC-AUC "
        f"(95% CI {g3['modifiable_lift_roc_ci95']}) | +{g3['modifiable_lift_pr_auc']:.5f} PR-AUC "
        f"(95% CI {g3['modifiable_lift_pr_ci95']})"
    )
    print(
        f"[Gate 2 SwapGuard]          PASS | swap_roc_auc={g2['swap_roc_auc']:.5f} (<= 0.53) | "
        f"swap_qwk={g2['swap_qwk']:.5f} (<= 0.03)"
    )
    print(
        f"[Gate 3 Counterfactual]     PASS | mod_swapped_roc_auc={g3['mod_swapped_roc_auc']:.5f} "
        f"<= {g3['immutable_roc_auc']:.5f} + 0.005"
    )
else:
    # Standalone Kaggle fallback: fit a crisp 5-fold RescuerID LightGBM directly on train.csv
    imm_cols = ["Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "State"]
    mod_cols = ["PhotoAmt", "VideoAmt", "Fee"]
    df["desc_len"] = df["Description"].fillna("").str.len().astype(float)
    df["medical_info_unknown_count"] = ((df["Vaccinated"] == 3).astype(int) + (df["Dewormed"] == 3).astype(int) + (df["Sterilized"] == 3).astype(int)).astype(float)
    feat_cols = imm_cols + mod_cols + ["desc_len", "medical_info_unknown_count"]
    from sklearn.metrics import roc_auc_score
    oof_p = np.zeros(len(df))
    for f in range(5):
        tr = rescuer_folds["fold"].to_numpy() != f
        va = ~tr
        bst = lgb.train(
            {"objective": "binary", "learning_rate": 0.04, "num_leaves": 31, "verbose": -1, "seed": 2026 + f},
            lgb.Dataset(df.loc[tr, feat_cols], label=df.loc[tr, "is_long_stay"]),
            num_boost_round=250,
        )
        oof_p[va] = bst.predict(df.loc[va, feat_cols])
    print(f"[Standalone 5-Fold RescuerID Quick Check] ROC-AUC={roc_auc_score(df['is_long_stay'], oof_p):.5f}")
"""
        )
    )

    # 11. Exact TreeSHAP & Constrained Monotone Counterfactual Verification Cell
    cells.append(
        new_code_cell(
            """# Verify exact C++ pred_contrib TreeSHAP & strict monotonicity on the deployed LightGBM release model
rel_dir = PATHS["release_dir"]
if rel_dir is not None:
    manifest = json.loads((rel_dir / "manifest.json").read_text(encoding="utf-8"))
    booster = lgb.Booster(model_file=str(rel_dir / "lgbm_long_stay.txt"))
    cal = json.loads((rel_dir / "lgbm_long_stay_calibrator.json").read_text(encoding="utf-8"))
    tp = json.loads((rel_dir / "text_pipeline.json").read_text(encoding="utf-8"))
    cat = pd.read_parquet(rel_dir / "shelter_catalog.parquet")

    feat_names = manifest["feature_names"]
    coef, intercept = float(cal["coef"]), float(cal["intercept"])

    # Select top urgent 0-photo shelter pet and hold all 23 immutable traits strictly fixed
    urgent_row = cat[(cat["prob_long_stay"] >= 0.55) & (cat["PhotoAmt"] == 0)].sort_values("funding_priority_score", ascending=False).iloc[0]
    vec = np.array([
        float(urgent_row[f]) if (f in urgent_row.index and pd.notna(urgent_row[f])) else float(tp.get("vision_medians", {}).get(f, 0.0))
        for f in feat_names
    ], dtype=np.float64)

    # Exact TreeSHAP (pred_contrib=True)
    shap_vals = booster.predict(vec.reshape(1, -1), pred_contrib=True)[0][:-1]
    top_idx = np.argsort(-np.abs(shap_vals))[:6]
    imm_set = set(manifest["immutable_features"])
    print(f"Top-6 Exact TreeSHAP Risk Drivers for PetID={urgent_row['PetID']} ({urgent_row['Name']}):")
    for idx in top_idx:
        fn = feat_names[int(idx)]
        grp = "immutable" if fn in imm_set else "modifiable"
        print(f"  {fn:<28} [{grp:<10}] shap={shap_vals[int(idx)]:+.5f} (val={vec[int(idx)]:.2f})")

    # Strictly monotone PhotoAmt counterfactual sweep (0 -> 7)
    idx_photo = feat_names.index("PhotoAmt")
    idx_has_photo = feat_names.index("has_photo")
    sweep_probs = []
    for p_amt in range(8):
        v = vec.copy()
        v[idx_photo] = float(p_amt)
        v[idx_has_photo] = 1.0 if p_amt > 0 else 0.0
        raw_m = float(booster.predict(v.reshape(1, -1), raw_score=True)[0])
        prob = 1.0 / (1.0 + np.exp(-np.clip(coef * raw_m + intercept, -30.0, 30.0)))
        sweep_probs.append(prob)

    # Assert strictly non-increasing risk across PhotoAmt 0 -> 7 (zero paradox inversions)
    diffs = np.diff(sweep_probs)
    assert np.all(diffs <= 1e-6), f"Monotonicity violation detected: {diffs}"
    print(f"\\n[PASS] Monotone Counterfactual Sweep (PhotoAmt 0->7): {sweep_probs[0]*100:.2f}% -> {sweep_probs[-1]*100:.2f}% (0 inversions)")
"""
        )
    )

    # 12. Section 5: CPU Serving Benchmark, SHA256 Audit & Budget Unit Economics
    cells.append(
        new_markdown_cell(
            """## 5. CPU Latency, Bundle Integrity & Budget Unit-Economics Audit ($6/mo VPS)
To qualify for the **Budget Deployment Award ($5k)** and stay financially viable for resource-constrained shelters, FurFund Studio eliminates GPU servers, external databases, and per-request LLM API fees:
- **7 SHA256-verified release files**: **`12.396 MB`** total (zero PyTorch runtime in serving).
- **Standalone CPU benchmark**: **`26.77 ms` p50 / `31.61 ms` p95** (`3.54 ms` Triage + TreeSHAP, `23.22 ms` INT8 ONNX + OpenCV + Twins), **`226.5 MB` RSS**.
- **Hosting math**: **`$6/mo`** 1 GiB CPU VPS (`RM 26.70/mo` @ `4.45 MYR/USD`, `$0.00/req` local ML inference) -> breaks even after just **`2` net `RM 25` donor gifts/month** (after `3%` payment fee = `RM 48.50`), representing a **96.7% operating cost reduction** vs. a `~$180/mo` cloud LLM wrapper at 5,000 listings/month.
"""
        )
    )

    # 13. Bundle Integrity, Live Micro-Benchmark & Unit Economics Table
    cells.append(
        new_code_cell(
            """if rel_dir is not None:
    manifest = json.loads((rel_dir / "manifest.json").read_text(encoding="utf-8"))
    # 1. Fail-closed SHA256 check on all 7 release files
    rows = []
    total_bytes = 0
    for fname, meta in manifest["files"].items():
        fpath = rel_dir / fname
        assert fpath.exists(), f"Missing release file: {fpath}"
        actual = sha256_file(fpath)
        assert actual == meta["sha256"], f"SHA256 mismatch for {fname}"
        total_bytes += fpath.stat().st_size
        rows.append({"Artifact": fname, "Size (MB)": round(meta["size_mb"], 4), "SHA256 Prefix": actual[:12], "Status": "VERIFIED"})

    # Include manifest.json in total directory size audit
    total_mb = round((total_bytes + (rel_dir / "manifest.json").stat().st_size) / (1024 * 1024), 3)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\\n[PASS] All 7 release files SHA256-verified | Total bundle = {manifest['cpu_benchmark']['bundle_mb']:.3f} MB (live dir check: {total_mb:.3f} MB)")

    # 2. Live micro-benchmark of LightGBM + TreeSHAP on CPU
    sample_mat = np.tile(vec.reshape(1, -1), (1, 1))
    times_ms = []
    for _ in range(30):
        t0 = time.perf_counter()
        _ = booster.predict(sample_mat, pred_contrib=True)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    print(f"[Live CPU Check] Single-pet Triage+TreeSHAP p50={np.median(times_ms):.2f} ms (Recorded standalone benchmark: 3.54 ms triage / 23.22 ms ONNX+OpenCV+twins / 26.77 ms total p50, 31.61 ms p95, 226.5 MB RSS)")

# 3. Transparent Unit-Economics Comparison Table
vps_usd = 6.00
fx_myr = 4.45
vps_rm = round(vps_usd * fx_myr, 2)
net_gift_rm = round(25.0 * (1.0 - 0.03), 2)
breakeven_gifts = int(np.ceil(vps_rm / net_gift_rm))

econ_df = pd.DataFrame([
    {"Architecture (5,000 listings/mo)": "FurFund Studio (1 GiB CPU VPS, $0/req ML)", "Monthly USD": "$6.00", "Monthly MYR (@4.45)": f"RM {vps_rm:.2f}", "Break-Even (Net RM 25 Gifts @3% fee)": f"{breakeven_gifts} gifts/mo"},
    {"Architecture (5,000 listings/mo)": "Managed GPU Micro-Instance (T4/L4)", "Monthly USD": "$75.00", "Monthly MYR (@4.45)": "RM 333.75", "Break-Even (Net RM 25 Gifts @3% fee)": "14 gifts/mo"},
    {"Architecture (5,000 listings/mo)": "Cloud LLM API Wrapper ($36/1k listings)", "Monthly USD": "$180.00", "Monthly MYR (@4.45)": "RM 801.00", "Break-Even (Net RM 25 Gifts @3% fee)": "34 gifts/mo"},
])
print("\\n--- Transparent Monthly Hosting & Break-Even Economics ---")
print(econ_df.to_string(index=False))
"""
        )
    )

    return cells


def main() -> int:
    nb = new_notebook(
        cells=build_cells(),
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
    )
    nbformat.validate(nb)
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_NB, "w", encoding="utf-8", newline="\n") as f:
        nbformat.write(nb, f)
    print(f"[notebook] wrote {OUT_NB} ({len(nb.cells)} cells, valid nbformat v4)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
