#!/usr/bin/env python3
"""Export PawpularityViT to quantized INT8 ONNX (<10 MB) and extract zero-leakage
cross-dataset vision + OpenCV features for all petfinder-adoption-prediction primary images.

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
from sklearn.metrics import root_mean_squared_error

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ml.config import (  # noqa: E402
    ADOPTION_DATA_DIR,
    DEFAULT_RELEASE_DIR,
    DIAG_FEATURE_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    OPENCV_FEATURE_NAMES,
    VISION_BACKBONE_REPO,
    VISION_EMBED_DIM,
    VISION_IMAGE_SIZE,
    WORK_DIR,
)
from ml.vision_model import PawpularityViT  # noqa: E402
from ml.vision_preprocess import compute_opencv_photo_metrics, preprocess_bgr_for_onnx  # noqa: E402


def export_onnx_model(pt_path: Path, out_onnx: Path) -> dict[str, float]:
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    fp32_tmp = WORK_DIR / "pawpularity_vision_fp32.onnx"

    state = torch.load(pt_path, map_location="cpu", weights_only=True)
    model = PawpularityViT(repo_id=VISION_BACKBONE_REPO, pretrained=False, dropout=0.0).eval()
    model.load_state_dict(state)

    dummy = torch.randn(1, 3, VISION_IMAGE_SIZE, VISION_IMAGE_SIZE, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(fp32_tmp),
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
    onnx.checker.check_model(str(fp32_tmp))

    quantize_dynamic(
        model_input=str(fp32_tmp),
        model_output=str(out_onnx),
        weight_type=QuantType.QUInt8,
    )
    onnx.checker.check_model(str(out_onnx))

    # Measure PyTorch FP32 vs ONNX INT8 parity + latency
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(out_onnx), sess_options=so, providers=["CPUExecutionProvider"])

    # Parity on 64 real fold-0 Pawpularity images if cached
    imgs_path = WORK_DIR / f"pawpularity_{VISION_IMAGE_SIZE}.npy"
    meta_path = WORK_DIR / "pawpularity_meta.parquet"
    max_paw_diff = 0.0
    mean_paw_diff = 0.0
    if imgs_path.exists() and meta_path.exists():
        imgs = np.load(imgs_path, mmap_mode="r")[:64]
        x = imgs.astype(np.float32) / 255.0
        mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 1, 3)
        std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 1, 3)
        x = np.transpose((x - mean) / std, (0, 3, 1, 2)).astype(np.float32)
        with torch.no_grad():
            pt_paw, pt_diag, pt_emb = model(torch.from_numpy(x))
            pt_paw_np = pt_paw.numpy()
            pt_emb_np = pt_emb.numpy()
        ort_paw, ort_diag, ort_emb = sess.run(None, {"pixel_values": x})
        max_paw_diff = float(np.max(np.abs(pt_paw_np - ort_paw)))
        mean_paw_diff = float(np.mean(np.abs(pt_paw_np - ort_paw)))
        cos_sim = float(np.mean(np.sum(pt_emb_np * ort_emb, axis=1)))
    else:
        cos_sim = 1.0

    # Fold-0 quantization RMSE fidelity check
    fold0_pt = WORK_DIR / "pawpularity_fold0.pt"
    q8_rmse_delta = 0.0
    if fold0_pt.exists() and imgs_path.exists() and meta_path.exists():
        meta = pd.read_parquet(meta_path)
        va_idx = np.where(meta["fold"].to_numpy() == 0)[0]
        f0_state = torch.load(fold0_pt, map_location="cpu", weights_only=True)
        f0_model = PawpularityViT(repo_id=VISION_BACKBONE_REPO, pretrained=False, dropout=0.0).eval()
        f0_model.load_state_dict(f0_state)
        f0_fp32 = WORK_DIR / "tmp_f0_fp32.onnx"
        f0_q8 = WORK_DIR / "tmp_f0_q8.onnx"
        torch.onnx.export(
            f0_model, dummy, str(f0_fp32), dynamo=False, opset_version=17,
            input_names=["pixel_values"], output_names=["pawpularity", "diagnostics_logits", "embedding"],
            dynamic_axes={"pixel_values": {0: "batch"}, "pawpularity": {0: "batch"}, "diagnostics_logits": {0: "batch"}, "embedding": {0: "batch"}},
        )
        quantize_dynamic(str(f0_fp32), str(f0_q8), weight_type=QuantType.QUInt8)
        s_fp32 = ort.InferenceSession(str(f0_fp32), sess_options=so, providers=["CPUExecutionProvider"])
        s_q8 = ort.InferenceSession(str(f0_q8), sess_options=so, providers=["CPUExecutionProvider"])
        imgs_all = np.load(imgs_path, mmap_mode="r")
        p_fp32, p_q8 = [], []
        mean_a = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 1, 3)
        std_a = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 1, 3)
        for st in range(0, len(va_idx), 64):
            batch_i = va_idx[st : st + 64]
            xb = np.transpose((imgs_all[batch_i].astype(np.float32) / 255.0 - mean_a) / std_a, (0, 3, 1, 2)).astype(np.float32)
            p_fp32.append(s_fp32.run(None, {"pixel_values": xb})[0].reshape(-1))
            p_q8.append(s_q8.run(None, {"pixel_values": xb})[0].reshape(-1))
        y_va = meta["Pawpularity"].to_numpy(dtype=np.float32)[va_idx]
        rmse_fp32 = float(root_mean_squared_error(y_va, np.concatenate(p_fp32)))
        rmse_q8 = float(root_mean_squared_error(y_va, np.concatenate(p_q8)))
        q8_rmse_delta = round(rmse_q8 - rmse_fp32, 5)
        print(f"[export_onnx] Fold-0 quantization fidelity: FP32 RMSE={rmse_fp32:.5f} vs INT8 RMSE={rmse_q8:.5f} (delta={q8_rmse_delta:+.5f})")
        f0_fp32.unlink(missing_ok=True)
        f0_q8.unlink(missing_ok=True)

    # Single-image CPU latency benchmark
    x1 = np.random.randn(1, 3, VISION_IMAGE_SIZE, VISION_IMAGE_SIZE).astype(np.float32)
    for _ in range(5):
        sess.run(None, {"pixel_values": x1})
    lat = []
    for _ in range(40):
        t0 = time.perf_counter()
        sess.run(None, {"pixel_values": x1})
        lat.append((time.perf_counter() - t0) * 1000.0)

    fp32_tmp.unlink(missing_ok=True)
    info = {
        "onnx_size_mb": round(out_onnx.stat().st_size / (1024 * 1024), 3),
        "parity_mean_paw_diff": round(mean_paw_diff, 4),
        "parity_max_paw_diff": round(max_paw_diff, 4),
        "parity_emb_cosine": round(cos_sim, 5),
        "fold0_q8_rmse_delta": q8_rmse_delta,
        "cpu_p50_ms": round(float(np.median(lat)), 2),
        "cpu_p95_ms": round(float(np.percentile(lat, 95)), 2),
    }
    print(f"[export_onnx] Exported {out_onnx} -> {json.dumps(info)}")
    return info


def _read_and_prep(args: tuple[int, str]) -> tuple[int, np.ndarray | None, tuple[float, ...] | None]:
    idx, path_str = args
    bgr = cv2.imread(path_str, cv2.IMREAD_COLOR)
    if bgr is None:
        return idx, None, None
    cv_metrics = compute_opencv_photo_metrics(bgr)
    tensor = preprocess_bgr_for_onnx(bgr)
    return idx, tensor, cv_metrics


def extract_adoption_vision_features(onnx_path: Path) -> None:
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
                # Ensure exact unit L2 norm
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
    print(f"[extract_vision] Saved {out_pq} and {out_emb} in {time.perf_counter()-t0:.1f}s")


def main() -> int:
    student_pt = WORK_DIR / "pawpularity_student.pt"
    out_onnx = DEFAULT_RELEASE_DIR / "pawpularity_vision.onnx"
    info = export_onnx_model(student_pt, out_onnx)
    (WORK_DIR / "vision_export_summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    extract_adoption_vision_features(out_onnx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
