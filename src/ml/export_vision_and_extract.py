#!/usr/bin/env python3
"""Export PawpularityViT to quantized INT8 ONNX (<10 MB), compute exact 5-fold ONNX OOF
with fail-closed eval_gate verification, and extract zero-leakage cross-dataset vision +
OpenCV features for all petfinder-adoption-prediction primary images.

Run with CPU env (`D:\\minianaconda\\python.exe`) via `tools/gpuq.py --cpu`.
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "eval") not in sys.path:
    sys.path.insert(0, str(ROOT / "eval"))

import eval_gate  # noqa: E402
from ml.config import (  # noqa: E402
    ADOPTION_DATA_DIR,
    DEFAULT_RELEASE_DIR,
    DIAG_FEATURE_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    OPENCV_FEATURE_NAMES,
    PAWPULARITY_DIAG_COLS,
    VISION_BACKBONE_REPO,
    VISION_EMBED_DIM,
    VISION_IMAGE_SIZE,
    WORK_DIR,
)
from ml.vision_model import PawpularityViT  # noqa: E402
from ml.vision_preprocess import compute_opencv_photo_metrics, preprocess_bgr_for_onnx  # noqa: E402


def export_and_quantize_checkpoint(pt_path: Path, out_onnx: Path, tmp_fp32: Path) -> None:
    """Single canonical FP32 -> INT8 QUInt8 ONNX export pipeline used for both 5-fold OOF and production."""
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    state = torch.load(pt_path, map_location="cpu", weights_only=True)
    model = PawpularityViT(repo_id=VISION_BACKBONE_REPO, pretrained=False, dropout=0.0).eval()
    model.load_state_dict(state)

    dummy = torch.randn(1, 3, VISION_IMAGE_SIZE, VISION_IMAGE_SIZE, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(tmp_fp32),
        dynamo=False,
        opset_version=17,
        do_constant_folding=True,
        input_names=["pixel_values"],
        output_names=["pawpularity", "diagnostics_logits", "embedding"],
        dynamic_axes={
            "pixel_values": {0: "batch"},
            "pawpularity": {0: "batch"},
            "diagnostics_logits": {0: "batch"},
            "embedding": {0: "batch"},
        },
    )
    onnx.checker.check_model(str(tmp_fp32))

    quantize_dynamic(
        model_input=str(tmp_fp32),
        model_output=str(out_onnx),
        weight_type=QuantType.QUInt8,
    )
    onnx.checker.check_model(str(out_onnx))
    tmp_fp32.unlink(missing_ok=True)


def run_onnx_b1_parallel(
    onnx_path: Path,
    images: np.ndarray,
    indices: np.ndarray,
    n_workers: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic single-sample (B=1) ONNX CPU inference matching live serving bit-for-bit.

    Running B=1 ensures DynamicQuantizeLinear activation scales depend strictly on the single
    image itself (zero cross-sample batch dependence -> exact 0.0 SwapGuard arm parity and
    bit-exact catalog-to-live serving parity).
    """
    mean_a = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std_a = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    chunks = np.array_split(indices, n_workers)

    def _worker(sub_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        p_out = np.empty(len(sub_idx), dtype=np.float32)
        d_out = np.empty((len(sub_idx), len(PAWPULARITY_DIAG_COLS)), dtype=np.float32)
        for k, idx in enumerate(sub_idx):
            x = (images[int(idx)].astype(np.float32) / 255.0 - mean_a) / std_a
            x = np.transpose(x, (2, 0, 1))[None, ...].astype(np.float32)
            paw, diag_logits, _ = sess.run(None, {"pixel_values": x})
            p_out[k] = float(np.clip(paw.reshape(-1)[0], 0.0, 100.0))
            d_out[k] = 1.0 / (1.0 + np.exp(-np.clip(diag_logits.reshape(-1), -30.0, 30.0)))
        return p_out, d_out

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        parts = list(ex.map(_worker, chunks))
    return (
        np.concatenate([p[0] for p in parts], axis=0),
        np.concatenate([p[1] for p in parts], axis=0),
    )


def evaluate_5fold_onnx_oof() -> dict[str, object]:
    """Export & quantize all 5 inner-selected fold models to ONNX INT8 and compute exact 5-fold ONNX OOF."""
    t0 = time.perf_counter()
    imgs = np.load(WORK_DIR / f"pawpularity_{VISION_IMAGE_SIZE}.npy", mmap_mode="r")
    meta = pd.read_parquet(WORK_DIR / "pawpularity_meta.parquet")
    n = len(meta)
    folds = meta["fold"].to_numpy(dtype=int)
    y_diag = meta[PAWPULARITY_DIAG_COLS].to_numpy(dtype=np.float32)
    perm = eval_gate.get_within_fold_derangement(folds, seed=2026)

    oof_paw = np.zeros(n, dtype=np.float32)
    oof_paw_swapped = np.zeros(n, dtype=np.float32)
    oof_diag = np.zeros((n, len(PAWPULARITY_DIAG_COLS)), dtype=np.float32)

    for f in range(5):
        fold_pt = WORK_DIR / f"pawpularity_fold{f}.pt"
        if not fold_pt.exists():
            raise FileNotFoundError(f"Missing fold checkpoint {fold_pt}. Run train_pawpularity.py first.")
        tmp_fp32 = WORK_DIR / f"tmp_fold{f}_fp32.onnx"
        tmp_q8 = WORK_DIR / f"tmp_fold{f}_q8.onnx"
        export_and_quantize_checkpoint(fold_pt, tmp_q8, tmp_fp32)

        va_idx = np.where(folds == f)[0]
        vp, vd = run_onnx_b1_parallel(tmp_q8, imgs, va_idx, n_workers=4)
        sp, _ = run_onnx_b1_parallel(tmp_q8, imgs, perm[va_idx], n_workers=4)
        oof_paw[va_idx] = vp
        oof_diag[va_idx] = vd
        oof_paw_swapped[va_idx] = sp
        tmp_q8.unlink(missing_ok=True)
        print(f"[onnx_5fold_oof] fold={f} evaluated at B=1 ({len(va_idx)} images)", flush=True)

    # Hard assertion: identical SwapGuard inference in ONNX too (diff < 1e-5 for 100% of rows)
    max_swap_diff = float(np.max(np.abs(oof_paw_swapped - oof_paw[perm])))
    print(f"[onnx_5fold_oof] SwapGuard arm parity max_abs_diff={max_swap_diff:.8f} (limit < 1e-5)")
    if max_swap_diff >= 1e-5:
        raise RuntimeError(f"ONNX SwapGuard arm parity violation: max_abs_diff={max_swap_diff}")

    oof_df = pd.DataFrame(
        {
            "Id": meta["Id"].astype(str),
            "fold": folds,
            "pred_pawpularity": oof_paw,
            "pred_pawpularity_swapped": oof_paw_swapped,
        }
    )
    for j, col in enumerate(PAWPULARITY_DIAG_COLS):
        oof_df[f"true_{col}"] = y_diag[:, j].astype(int)
        oof_df[f"pred_{col}"] = oof_diag[:, j]

    oof_onnx_path = WORK_DIR / "oof_pawpularity_onnx.parquet"
    oof_df.to_parquet(oof_onnx_path, index=False)

    gate_onnx = eval_gate.evaluate_pawpularity_oof(oof_df)
    if not (gate_onnx["all_gates_pass"] and gate_onnx["swapguard_pass"]):
        raise RuntimeError(f"5-fold ONNX Pawpularity OOF failed eval_gate: {gate_onnx}")

    # Compare against PyTorch FP32 5-fold OOF
    pt_oof_path = WORK_DIR / "oof_pawpularity_pytorch.parquet"
    gate_pt = eval_gate.evaluate_pawpularity_oof(pd.read_parquet(pt_oof_path))
    if not (gate_pt["all_gates_pass"] and gate_pt["swapguard_pass"]):
        raise RuntimeError(f"5-fold PyTorch Pawpularity OOF failed eval_gate: {gate_pt}")

    rmse_delta = round(gate_onnx["metrics"]["rmse"] - gate_pt["metrics"]["rmse"], 5)
    dt = round(time.perf_counter() - t0, 2)
    print(
        f"[onnx_5fold_oof] EXACT 5-FOLD ONNX OOF: RMSE={gate_onnx['metrics']['rmse']:.5f} "
        f"(vs PyTorch FP32 {gate_pt['metrics']['rmse']:.5f}, quant_delta={rmse_delta:+.5f}) | "
        f"r={gate_onnx['metrics']['pearson_r']:.5f} | diag_auc={gate_onnx['metrics']['diag_mean_roc_auc']:.5f} "
        f"| SwapGuard PASS ({dt}s)"
    )
    return {
        "onnx_5fold_wall_s": dt,
        "onnx_swap_parity_max_diff": round(max_swap_diff, 8),
        "onnx_5fold_rmse_delta_vs_fp32": rmse_delta,
        "oof_onnx_path": str(oof_onnx_path),
        "oof_pytorch_path": str(pt_oof_path),
        "onnx_oof_gate": gate_onnx,
        "pytorch_oof_gate": gate_pt,
    }


def export_production_onnx(pt_path: Path, out_onnx: Path) -> dict[str, float]:
    tmp_fp32 = WORK_DIR / "pawpularity_vision_fp32.onnx"
    export_and_quantize_checkpoint(pt_path, out_onnx, tmp_fp32)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(out_onnx), sess_options=so, providers=["CPUExecutionProvider"])

    # Verify PyTorch FP32 vs INT8 ONNX parity on 64 real Pawpularity images
    state = torch.load(pt_path, map_location="cpu", weights_only=True)
    model = PawpularityViT(repo_id=VISION_BACKBONE_REPO, pretrained=False, dropout=0.0).eval()
    model.load_state_dict(state)

    imgs = np.load(WORK_DIR / f"pawpularity_{VISION_IMAGE_SIZE}.npy", mmap_mode="r")[:64]
    mean_a = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 1, 3)
    std_a = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 1, 3)
    x = np.transpose((imgs.astype(np.float32) / 255.0 - mean_a) / std_a, (0, 3, 1, 2)).astype(np.float32)
    with torch.no_grad():
        pt_paw, _, pt_emb = model(torch.from_numpy(x))
        pt_paw_np = pt_paw.numpy()
        pt_emb_np = pt_emb.numpy()
    ort_paw, _, ort_emb = sess.run(None, {"pixel_values": x})
    mean_paw_diff = float(np.mean(np.abs(pt_paw_np - ort_paw)))
    max_paw_diff = float(np.max(np.abs(pt_paw_np - ort_paw)))
    cos_sim = float(np.mean(np.sum(pt_emb_np * ort_emb, axis=1)))

    # Single-image CPU latency benchmark
    x1 = np.random.randn(1, 3, VISION_IMAGE_SIZE, VISION_IMAGE_SIZE).astype(np.float32)
    for _ in range(5):
        sess.run(None, {"pixel_values": x1})
    lat = []
    for _ in range(40):
        t0 = time.perf_counter()
        sess.run(None, {"pixel_values": x1})
        lat.append((time.perf_counter() - t0) * 1000.0)

    info = {
        "onnx_size_mb": round(out_onnx.stat().st_size / (1024 * 1024), 3),
        "parity_mean_paw_diff": round(mean_paw_diff, 4),
        "parity_max_paw_diff": round(max_paw_diff, 4),
        "parity_emb_cosine": round(cos_sim, 5),
        "cpu_p50_ms": round(float(np.median(lat)), 2),
        "cpu_p95_ms": round(float(np.percentile(lat, 95)), 2),
    }
    print(f"[export_onnx] Production model {out_onnx} -> {json.dumps(info)}")
    return info


def extract_adoption_vision_features(onnx_path: Path) -> float:
    t0 = time.perf_counter()
    train_df = pd.read_csv(ADOPTION_DATA_DIR / "train" / "train.csv", usecols=["PetID", "PhotoAmt"])
    pet_ids = train_df["PetID"].astype(str).tolist()
    n = len(pet_ids)
    img_dir = ADOPTION_DATA_DIR / "train_images"

    paw_scores = np.full(n, np.nan, dtype=np.float32)
    diag_probs = np.full((n, len(DIAG_FEATURE_NAMES)), np.nan, dtype=np.float32)
    cv_feats = np.full((n, len(OPENCV_FEATURE_NAMES)), np.nan, dtype=np.float32)
    embeddings = np.zeros((n, VISION_EMBED_DIM), dtype=np.float16)
    has_img = np.zeros(n, dtype=bool)
    relpaths = [""] * n

    existing_tasks: list[tuple[int, str]] = []
    for i, pid in enumerate(pet_ids):
        p = img_dir / f"{pid}-1.jpg"
        if p.exists():
            existing_tasks.append((i, str(p)))
            relpaths[i] = f"petfinder-adoption-prediction/train_images/{pid}-1.jpg"

    print(f"[extract_vision] Running B=1 ONNX + OpenCV on {len(existing_tasks)}/{n} primary shelter photos...")
    n_workers = 4
    task_chunks = [existing_tasks[i::n_workers] for i in range(n_workers)]

    def _extract_worker(
        chunk: list[tuple[int, str]],
    ) -> list[tuple[int, float, np.ndarray, np.ndarray, tuple[float, ...]]]:
        so_w = ort.SessionOptions()
        so_w.intra_op_num_threads = 2
        so_w.inter_op_num_threads = 1
        so_w.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_w = ort.InferenceSession(str(onnx_path), sess_options=so_w, providers=["CPUExecutionProvider"])
        out_rows = []
        for idx, path_str in chunk:
            bgr = cv2.imread(path_str, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            cvm = compute_opencv_photo_metrics(bgr)
            x1 = preprocess_bgr_for_onnx(bgr)[None, ...]
            paw_out, diag_logits, emb_out = sess_w.run(None, {"pixel_values": x1})
            paw_val = float(np.clip(paw_out.reshape(-1)[0], 0.0, 100.0))
            diag_p = (1.0 / (1.0 + np.exp(-np.clip(diag_logits.reshape(-1), -30.0, 30.0)))).astype(np.float32)
            emb = emb_out.reshape(-1)
            emb = (emb / (float(np.linalg.norm(emb)) + 1e-8)).astype(np.float16)
            out_rows.append((idx, paw_val, diag_p, emb, cvm))
        return out_rows

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        for worker_rows in ex.map(_extract_worker, task_chunks):
            for idx, paw_val, diag_p, emb, cvm in worker_rows:
                paw_scores[idx] = paw_val
                diag_probs[idx] = diag_p
                embeddings[idx] = emb
                cv_feats[idx] = cvm
                has_img[idx] = True
    print(f"[extract_vision] Completed {int(has_img.sum())}/{len(existing_tasks)} at B=1 ({time.perf_counter()-t0:.1f}s)", flush=True)

    feat_dict: dict[str, object] = {
        "PetID": pet_ids,
        "primary_image_relpath": relpaths,
        "has_primary_image": has_img.astype(int),
        "pawpularity_score": paw_scores,
    }
    for j, col in enumerate(DIAG_FEATURE_NAMES):
        feat_dict[col] = diag_probs[:, j]
    for j, col in enumerate(OPENCV_FEATURE_NAMES):
        feat_dict[col] = cv_feats[:, j]

    out_pq = WORK_DIR / "ap_vision_features.parquet"
    pd.DataFrame(feat_dict).to_parquet(out_pq, index=False)

    out_emb = WORK_DIR / "ap_embeddings.npz"
    np.savez_compressed(
        out_emb,
        pet_ids=np.array(pet_ids, dtype="<U16"),
        has_image=has_img,
        embeddings=embeddings,
    )
    dt = round(time.perf_counter() - t0, 2)
    print(f"[extract_vision] Saved {out_pq} and {out_emb} in {dt:.1f}s")
    return dt


def main() -> int:
    t0 = time.perf_counter()
    # 1. Exact 5-fold ONNX INT8 OOF verification (fail-closed BEFORE exporting production ONNX)
    oof_summary = evaluate_5fold_onnx_oof()

    # 2. Export production ONNX model
    student_pt = WORK_DIR / "pawpularity_student.pt"
    out_onnx = DEFAULT_RELEASE_DIR / "pawpularity_vision.onnx"
    prod_info = export_production_onnx(student_pt, out_onnx)

    # 3. Extract cross-dataset PetFinder Adoption features with production ONNX
    extract_s = extract_adoption_vision_features(out_onnx)

    summary = {
        **oof_summary,
        "production_export": prod_info,
        "extract_adoption_wall_s": extract_s,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    (WORK_DIR / "vision_export_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
