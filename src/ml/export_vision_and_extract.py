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


def run_onnx_on_indices(
    sess: ort.InferenceSession,
    images: np.ndarray,
    indices: np.ndarray,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic single-crop ONNX CPU inference on cached uint8 RGB images."""
    mean_a = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 1, 3)
    std_a = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 1, 3)
    paws = []
    diags = []
    for st in range(0, len(indices), batch_size):
        bi = indices[st : st + batch_size]
        xb = (images[bi].astype(np.float32) / 255.0 - mean_a) / std_a
        xb = np.transpose(xb, (0, 3, 1, 2)).astype(np.float32)
        p_out, d_logits, _ = sess.run(None, {"pixel_values": xb})
        paws.append(np.clip(p_out.reshape(-1), 0.0, 100.0))
        diags.append(1.0 / (1.0 + np.exp(-np.clip(d_logits, -30.0, 30.0))))
    return np.concatenate(paws, axis=0), np.concatenate(diags, axis=0)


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

    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    for f in range(5):
        fold_pt = WORK_DIR / f"pawpularity_fold{f}.pt"
        if not fold_pt.exists():
            raise FileNotFoundError(f"Missing fold checkpoint {fold_pt}. Run train_pawpularity.py first.")
        tmp_fp32 = WORK_DIR / f"tmp_fold{f}_fp32.onnx"
        tmp_q8 = WORK_DIR / f"tmp_fold{f}_q8.onnx"
        export_and_quantize_checkpoint(fold_pt, tmp_q8, tmp_fp32)

        sess = ort.InferenceSession(str(tmp_q8), sess_options=so, providers=["CPUExecutionProvider"])
        va_idx = np.where(folds == f)[0]
        vp, vd = run_onnx_on_indices(sess, imgs, va_idx, batch_size=64)
        sp, _ = run_onnx_on_indices(sess, imgs, perm[va_idx], batch_size=64)
        oof_paw[va_idx] = vp
        oof_diag[va_idx] = vd
        oof_paw_swapped[va_idx] = sp
        tmp_q8.unlink(missing_ok=True)
        print(f"[onnx_5fold_oof] fold={f} evaluated ({len(va_idx)} images)", flush=True)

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


def _read_and_prep(args: tuple[int, str]) -> tuple[int, np.ndarray | None, tuple[float, ...] | None]:
    idx, path_str = args
    bgr = cv2.imread(path_str, cv2.IMREAD_COLOR)
    if bgr is None:
        return idx, None, None
    cv_metrics = compute_opencv_photo_metrics(bgr)
    tensor = preprocess_bgr_for_onnx(bgr)
    return idx, tensor, cv_metrics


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

    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    existing_tasks: list[tuple[int, str]] = []
    for i, pid in enumerate(pet_ids):
        p = img_dir / f"{pid}-1.jpg"
        if p.exists():
            existing_tasks.append((i, str(p)))
            relpaths[i] = f"petfinder-adoption-prediction/train_images/{pid}-1.jpg"

    print(f"[extract_vision] Running ONNX + OpenCV on {len(existing_tasks)}/{n} primary shelter photos...")
    chunk_size = 256
    processed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for st in range(0, len(existing_tasks), chunk_size):
            sub = existing_tasks[st : st + chunk_size]
            results = list(ex.map(_read_and_prep, sub))
            valid_idx = []
            tensors = []
            for idx, tensor, cvm in results:
                if tensor is not None and cvm is not None:
                    valid_idx.append(idx)
                    tensors.append(tensor)
                    cv_feats[idx] = cvm
                    has_img[idx] = True
            if tensors:
                batch_x = np.stack(tensors, axis=0)
                paw_out, diag_logits, emb_out = sess.run(None, {"pixel_values": batch_x})
                paw_out = np.clip(paw_out.reshape(-1), 0.0, 100.0)
                diag_p = 1.0 / (1.0 + np.exp(-np.clip(diag_logits, -30.0, 30.0)))
                emb_norm = emb_out / (np.linalg.norm(emb_out, axis=1, keepdims=True) + 1e-8)
                for k, idx in enumerate(valid_idx):
                    paw_scores[idx] = paw_out[k]
                    diag_probs[idx] = diag_p[k]
                    embeddings[idx] = emb_norm[k].astype(np.float16)
            processed += len(sub)
            if processed % 2560 == 0 or processed == len(existing_tasks):
                print(f"[extract_vision] {processed}/{len(existing_tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)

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
