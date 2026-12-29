#!/usr/bin/env python3
"""Train 5-fold multi-task ViT-Tiny on frozen Pawpularity folds with strict inner-val
checkpoint selection (zero outer-fold peeking) and identical deterministic SwapGuard inference.

Run on RTX 4080 via:
  python tools/gpuq.py run --gpu --name pawpularity-vit -- D:\\minianaconda\\envs\\nanogpt\\python.exe src/ml/train_pawpularity.py --epochs 6 --batch-size 64 --backbone-lr 4e-5 --head-lr 6e-4
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, root_mean_squared_error
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "eval") not in sys.path:
    sys.path.insert(0, str(ROOT / "eval"))

import eval_gate  # noqa: E402
from ml.config import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    PAWPULARITY_DIAG_COLS,
    VISION_BACKBONE_REPO,
    VISION_IMAGE_SIZE,
    WORK_DIR,
)
from ml.vision_model import PawpularityViT  # noqa: E402


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class CachedImageDataset(Dataset):
    def __init__(
        self,
        images: np.ndarray,
        indices: np.ndarray,
        paw_targets: np.ndarray,
        diag_targets: np.ndarray,
    ) -> None:
        self.images = images
        self.indices = indices
        self.paw_targets = paw_targets
        self.diag_targets = diag_targets

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        idx = int(self.indices[i])
        img = self.images[idx]  # uint8 [H, W, 3]
        return (
            torch.from_numpy(img.copy()),
            torch.tensor(self.paw_targets[idx], dtype=torch.float32),
            torch.tensor(self.diag_targets[idx], dtype=torch.float32),
        )


def gpu_preprocess_and_augment(
    x_uint8: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    training: bool,
) -> torch.Tensor:
    """Fast GPU preprocessing: uint8 [B,H,W,3] -> ImageNet-normalized float32 [B,3,H,W]."""
    x = x_uint8.permute(0, 3, 1, 2).float() / 255.0
    if training:
        b = x.shape[0]
        flip_mask = torch.rand(b, device=x.device) < 0.5
        if flip_mask.any():
            x[flip_mask] = torch.flip(x[flip_mask], dims=[3])

        scales = torch.empty(b, device=x.device).uniform_(0.88, 1.0)
        max_shift = (1.0 - scales).clamp(min=0.0)
        tx = (torch.rand(b, device=x.device) * 2.0 - 1.0) * max_shift
        ty = (torch.rand(b, device=x.device) * 2.0 - 1.0) * max_shift
        theta = torch.zeros(b, 2, 3, device=x.device, dtype=x.dtype)
        theta[:, 0, 0] = scales
        theta[:, 1, 1] = scales
        theta[:, 0, 2] = tx
        theta[:, 1, 2] = ty
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

        bright = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.93, 1.07)
        contrast = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.93, 1.07)
        c_mean = x.mean(dim=(2, 3), keepdim=True)
        x = ((x - c_mean) * contrast + c_mean) * bright
        x = x.clamp(0.0, 1.0)

    return (x - mean) / std


@torch.no_grad()
def predict_loader_deterministic(
    model: PawpularityViT,
    loader: DataLoader,
    device: torch.device,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-crop deterministic FP32 inference used identically for normal & SwapGuard arms."""
    model.eval()
    paw_preds = []
    diag_preds = []
    for x_u8, _, _ in loader:
        x_u8 = x_u8.to(device, non_blocking=True)
        x = gpu_preprocess_and_augment(x_u8, mean, std, training=False)
        with torch.amp.autocast("cuda", enabled=False):
            p, d, _ = model(x)
            d_prob = torch.sigmoid(d)
        paw_preds.append(p.squeeze(-1).float().cpu().numpy())
        diag_preds.append(d_prob.float().cpu().numpy())
    return np.concatenate(paw_preds, axis=0), np.concatenate(diag_preds, axis=0)


@torch.no_grad()
def eval_inner_val_loss_and_metrics(
    model: PawpularityViT,
    loader: DataLoader,
    device: torch.device,
    mean: torch.Tensor,
    std: torch.Tensor,
    y_paw_val: np.ndarray,
    y_diag_val: np.ndarray,
) -> tuple[float, float, float]:
    """Evaluate inner validation fold using the exact multi-task objective (zero outer peeking)."""
    vp, vd = predict_loader_deterministic(model, loader, device, mean, std)
    rmse = float(root_mean_squared_error(y_paw_val, vp))
    p_prob = np.clip(vp / 100.0, 1e-5, 1.0 - 1e-5)
    y_p = np.clip(y_paw_val / 100.0, 1e-5, 1.0 - 1e-5)
    bce_paw = float(-np.mean(y_p * np.log(p_prob) + (1.0 - y_p) * np.log(1.0 - p_prob)))
    mse_paw = float(np.mean((p_prob - y_p) ** 2))
    vd_c = np.clip(vd, 1e-5, 1.0 - 1e-5)
    bce_diag = float(-np.mean(y_diag_val * np.log(vd_c) + (1.0 - y_diag_val) * np.log(1.0 - vd_c)))
    val_loss = bce_paw + 0.5 * mse_paw + 0.35 * bce_diag
    aucs = []
    for j in range(12):
        yt = (y_diag_val[:, j] > 0.5).astype(int)
        if len(np.unique(yt)) == 2:
            aucs.append(float(roc_auc_score(yt, vd[:, j])))
    mean_auc = float(np.mean(aucs)) if aucs else 0.0
    return val_loss, rmse, mean_auc


def build_optimizer_and_scheduler(
    model: PawpularityViT,
    epochs: int,
    steps_per_epoch: int,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
):
    bb_decay, bb_no_decay, hd_decay, hd_no_decay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = p.ndim < 2 or "bias" in name or "norm" in name.lower() or "embeddings" in name
        if name.startswith("backbone."):
            (bb_no_decay if is_no_decay else bb_decay).append(p)
        else:
            (hd_no_decay if is_no_decay else hd_decay).append(p)

    opt = torch.optim.AdamW(
        [
            {"params": bb_decay, "lr": backbone_lr, "weight_decay": weight_decay},
            {"params": bb_no_decay, "lr": backbone_lr, "weight_decay": 0.0},
            {"params": hd_decay, "lr": head_lr, "weight_decay": weight_decay},
            {"params": hd_no_decay, "lr": head_lr, "weight_decay": 0.0},
        ]
    )
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, steps_per_epoch // 2)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    return opt, sched


def compute_loss(
    paw_logit: torch.Tensor,
    diag_logits: torch.Tensor,
    aux_paw: torch.Tensor,
    aux_diag: torch.Tensor,
    y_paw: torch.Tensor,
    y_diag: torch.Tensor,
) -> torch.Tensor:
    y_p = (y_paw / 100.0).clamp(1e-4, 1.0 - 1e-4)
    p_logit = paw_logit.squeeze(-1)
    p_prob = torch.sigmoid(p_logit)
    loss_bce_paw = F.binary_cross_entropy_with_logits(p_logit, y_p)
    loss_mse_paw = F.mse_loss(p_prob, y_p)
    loss_diag = F.binary_cross_entropy_with_logits(diag_logits, y_diag)
    loss_aux = (
        F.binary_cross_entropy_with_logits(aux_paw.squeeze(-1), y_p)
        + 0.5 * F.binary_cross_entropy_with_logits(aux_diag, y_diag)
    )
    return loss_bce_paw + 0.5 * loss_mse_paw + 0.35 * loss_diag + 0.10 * loss_aux


def split_inner_val(
    tr_idx: np.ndarray,
    y_paw: np.ndarray,
    val_frac: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic stratified inner split inside outer training fold (zero outer-fold peeking)."""
    bins = pd.qcut(y_paw[tr_idx], q=10, labels=False, duplicates="drop")
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    in_tr_rel, in_va_rel = next(splitter.split(tr_idx, bins))
    return tr_idx[in_tr_rel], tr_idx[in_va_rel]


def train_one_model(
    images: np.ndarray,
    train_idx: np.ndarray,
    inner_val_idx: np.ndarray | None,
    paw_targets: np.ndarray,
    diag_targets: np.ndarray,
    epochs: int,
    batch_size: int,
    backbone_lr: float,
    head_lr: float,
    seed: int,
    device: torch.device,
    mean: torch.Tensor,
    std: torch.Tensor,
    tag: str,
) -> tuple[dict[str, torch.Tensor], int, float]:
    seed_everything(seed)
    model = PawpularityViT(repo_id=VISION_BACKBONE_REPO, pretrained=True, dropout=0.2).to(device)
    train_ds = CachedImageDataset(images, train_idx, paw_targets, diag_targets)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)

    val_loader = None
    if inner_val_idx is not None:
        val_ds = CachedImageDataset(images, inner_val_idx, paw_targets, diag_targets)
        val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=0)

    opt, sched = build_optimizer_and_scheduler(
        model,
        epochs=epochs,
        steps_per_epoch=len(train_loader),
        backbone_lr=backbone_lr,
        head_lr=head_lr,
        weight_decay=0.05,
    )

    best_loss = 1e9
    best_rmse = 1e9
    best_epoch = epochs
    best_state: dict[str, torch.Tensor] | None = None

    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        tr_loss = 0.0
        n_batches = 0
        for x_u8, y_paw, y_diag in train_loader:
            x_u8 = x_u8.to(device, non_blocking=True)
            y_paw = y_paw.to(device, non_blocking=True)
            y_diag = y_diag.to(device, non_blocking=True)

            x = gpu_preprocess_and_augment(x_u8, mean, std, training=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                paw_logit, diag_logits, _, aux_paw, aux_diag = model.forward_train(x)
                loss = compute_loss(paw_logit, diag_logits, aux_paw, aux_diag, y_paw, y_diag)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_loss += float(loss.item())
            n_batches += 1

        if val_loader is not None and inner_val_idx is not None:
            v_loss, rmse, mean_auc = eval_inner_val_loss_and_metrics(
                model, val_loader, device, mean, std,
                paw_targets[inner_val_idx], diag_targets[inner_val_idx],
            )
            dt = time.perf_counter() - t_ep
            marker = ""
            if v_loss < best_loss:
                best_loss = v_loss
                best_rmse = rmse
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                marker = " *"
            print(
                f"[{tag}] ep={ep}/{epochs} loss={tr_loss/max(1,n_batches):.4f} "
                f"inner_vloss={v_loss:.4f} inner_rmse={rmse:.4f} inner_diag_auc={mean_auc:.4f} ({dt:.1f}s){marker}",
                flush=True,
            )
        else:
            dt = time.perf_counter() - t_ep
            print(f"[{tag}] ep={ep}/{epochs} loss={tr_loss/max(1,n_batches):.4f} ({dt:.1f}s)", flush=True)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = ep

    assert best_state is not None
    return best_state, best_epoch, best_rmse


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Train 5-fold Pawpularity ViT-Tiny with strict inner-val selection + student."
    )
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--backbone-lr", type=float, default=4e-5)
    ap.add_argument("--head-lr", type=float, default=6e-4)
    ap.add_argument("--inner-val-frac", type=float, default=0.12)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print(f"[train_pawpularity] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})")

    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    img_path = WORK_DIR / f"pawpularity_{VISION_IMAGE_SIZE}.npy"
    meta_path = WORK_DIR / "pawpularity_meta.parquet"
    images = np.load(img_path, mmap_mode="r")
    meta = pd.read_parquet(meta_path)
    n = len(meta)
    folds = meta["fold"].to_numpy(dtype=int)
    y_paw = meta["Pawpularity"].to_numpy(dtype=np.float32)
    y_diag = meta[PAWPULARITY_DIAG_COLS].to_numpy(dtype=np.float32)

    # Genuine within-fold derangement for SwapGuard
    perm = eval_gate.get_within_fold_derangement(folds, seed=2026)

    oof_paw = np.zeros(n, dtype=np.float32)
    oof_paw_swapped = np.zeros(n, dtype=np.float32)
    oof_diag = np.zeros((n, len(PAWPULARITY_DIAG_COLS)), dtype=np.float32)
    best_epochs: list[int] = []
    inner_val_rmses: list[float] = []
    outer_fold_rmses: list[float] = []

    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]

        # Strict inner-val split carved ONLY from outer training fold (zero outer-fold peeking!)
        in_tr_idx, in_va_idx = split_inner_val(
            tr_idx=tr_idx,
            y_paw=y_paw,
            val_frac=args.inner_val_frac,
            seed=args.seed + f,
        )
        assert len(set(in_va_idx.tolist()) & set(va_idx.tolist())) == 0, "Inner/outer val overlap!"

        state, best_ep, in_rmse = train_one_model(
            images=images,
            train_idx=in_tr_idx,
            inner_val_idx=in_va_idx,
            paw_targets=y_paw,
            diag_targets=y_diag,
            epochs=args.epochs,
            batch_size=args.batch_size,
            backbone_lr=args.backbone_lr,
            head_lr=args.head_lr,
            seed=args.seed + f * 17,
            device=device,
            mean=mean,
            std=std,
            tag=f"fold{f}",
        )
        best_epochs.append(best_ep)
        inner_val_rmses.append(in_rmse)

        # Save EVERY fold's inner-selected checkpoint so export_vision_and_extract.py computes exact 5-fold ONNX OOF
        torch.save(state, WORK_DIR / f"pawpularity_fold{f}.pt")

        # Evaluate outer validation fold ONCE with inner-selected checkpoint at batch_size=1
        # (bit-exact sample independence between normal & SwapGuard arms and live B=1 serving!)
        model = PawpularityViT(repo_id=VISION_BACKBONE_REPO, pretrained=False, dropout=0.0).to(device)
        model.load_state_dict(state)

        va_loader = DataLoader(
            CachedImageDataset(images, va_idx, y_paw, y_diag),
            batch_size=1,
            shuffle=False,
            num_workers=0,
        )
        vp, vd = predict_loader_deterministic(model, va_loader, device, mean, std)
        oof_paw[va_idx] = vp
        oof_diag[va_idx] = vd
        outer_rmse = float(root_mean_squared_error(y_paw[va_idx], vp))
        outer_fold_rmses.append(outer_rmse)

        swap_loader = DataLoader(
            CachedImageDataset(images, perm[va_idx], y_paw, y_diag),
            batch_size=1,
            shuffle=False,
            num_workers=0,
        )
        sp, _ = predict_loader_deterministic(model, swap_loader, device, mean, std)
        oof_paw_swapped[va_idx] = sp
        print(
            f"[fold{f}] OUTER ONE-SHOT EVAL (inner_ep={best_ep}, inner_rmse={in_rmse:.4f}): outer_rmse={outer_rmse:.4f}",
            flush=True,
        )

    # Hard assertion: identical inference for normal and SwapGuard arms (diff < 1e-5 for 100% of rows)
    max_swap_perm_diff = float(np.max(np.abs(oof_paw_swapped - oof_paw[perm])))
    print(f"[train_pawpularity] SwapGuard arm parity max_abs_diff={max_swap_perm_diff:.8f} (limit < 1e-5)")
    if max_swap_perm_diff >= 1e-5:
        raise RuntimeError(f"Asymmetric SwapGuard inference detected: max_diff={max_swap_perm_diff}")

    # Save PyTorch FP32 5-fold OOF (both canonical name and legacy alias)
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

    oof_pt_path = WORK_DIR / "oof_pawpularity_pytorch.parquet"
    oof_df.to_parquet(oof_pt_path, index=False)

    gate_pt = eval_gate.evaluate_pawpularity_oof(oof_df)
    print(f"\n[train_pawpularity] PyTorch FP32 5-Fold OOF Gate: {json.dumps(gate_pt['metrics'])}")
    if not gate_pt["all_gates_pass"]:
        raise RuntimeError(f"PyTorch Pawpularity OOF failed eval_gate: {gate_pt}")

    # Train single self-distilled full-data production student using CV-median inner-selected epoch
    student_epochs = int(round(float(np.median(best_epochs))))
    student_epochs = max(3, min(student_epochs, args.epochs))
    soft_paw = (0.70 * y_paw + 0.30 * oof_paw).astype(np.float32)
    soft_diag = (0.80 * y_diag + 0.20 * oof_diag).astype(np.float32)
    all_idx = np.arange(n, dtype=int)
    print(f"[train_pawpularity] Training full-data self-distilled student for {student_epochs} epochs...")
    student_state, _, _ = train_one_model(
        images=images,
        train_idx=all_idx,
        inner_val_idx=None,
        paw_targets=soft_paw,
        diag_targets=soft_diag,
        epochs=student_epochs,
        batch_size=args.batch_size,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        seed=args.seed + 999,
        device=device,
        mean=mean,
        std=std,
        tag="student",
    )
    student_pt = WORK_DIR / "pawpularity_student.pt"
    torch.save(student_state, student_pt)

    wall_s = time.perf_counter() - t0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024**2)) if device.type == "cuda" else 0.0
    )
    summary = {
        "backbone": VISION_BACKBONE_REPO,
        "selection_protocol": "inner_12pct_stratified_val_zero_outer_peeking",
        "inference_arm_parity_max_diff": round(max_swap_perm_diff, 8),
        "pytorch_oof_gate": gate_pt,
        "inner_val_rmses": [round(x, 5) for x in inner_val_rmses],
        "outer_fold_rmses": [round(x, 5) for x in outer_fold_rmses],
        "best_epochs": best_epochs,
        "student_epochs": student_epochs,
        "wall_s": round(wall_s, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "vram_scope": "torch.cuda.max_memory_allocated() inside train_pawpularity.py",
        "oof_pytorch_path": str(oof_pt_path),
        "student_pt": str(student_pt),
    }
    (WORK_DIR / "pawpularity_train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train_pawpularity] Done in {wall_s:.2f}s (peak_vram={peak_vram_mb:.1f} MiB). Saved {student_pt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
