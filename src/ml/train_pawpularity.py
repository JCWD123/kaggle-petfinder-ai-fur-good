#!/usr/bin/env python3
"""Train 5-fold multi-task ViT-Tiny on frozen Pawpularity folds + self-distilled student.

Run on RTX 4080 via:
  python tools/gpuq.py run --gpu --name pawpularity-vit -- D:\\minianaconda\\envs\\nanogpt\\python.exe src/ml/train_pawpularity.py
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
        # Random horizontal flip per sample
        flip_mask = torch.rand(b, device=x.device) < 0.5
        if flip_mask.any():
            x[flip_mask] = torch.flip(x[flip_mask], dims=[3])

        # Mild random zoom/crop via affine grid (keeps framing & avoids distorting Blur/Occlusion)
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

        # Mild brightness/contrast jitter (preserves diagnostic semantics)
        bright = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.93, 1.07)
        contrast = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.93, 1.07)
        c_mean = x.mean(dim=(2, 3), keepdim=True)
        x = ((x - c_mean) * contrast + c_mean) * bright
        x = x.clamp(0.0, 1.0)

    return (x - mean) / std


@torch.no_grad()
def predict_loader(
    model: PawpularityViT,
    loader: DataLoader,
    device: torch.device,
    mean: torch.Tensor,
    std: torch.Tensor,
    tta: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    paw_preds = []
    diag_preds = []
    for x_u8, _, _ in loader:
        x_u8 = x_u8.to(device, non_blocking=True)
        x = gpu_preprocess_and_augment(x_u8, mean, std, training=False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p1, d1, _ = model(x)
            d1_prob = torch.sigmoid(d1)
            if tta:
                p2, d2, _ = model(torch.flip(x, dims=[3]))
                p1 = 0.5 * (p1 + p2)
                d1_prob = 0.5 * (d1_prob + torch.sigmoid(d2))
        paw_preds.append(p1.squeeze(-1).float().cpu().numpy())
        diag_preds.append(d1_prob.float().cpu().numpy())
    return np.concatenate(paw_preds, axis=0), np.concatenate(diag_preds, axis=0)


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
    warmup_steps = max(1, steps_per_epoch)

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


def train_one_model(
    images: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray | None,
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
) -> tuple[dict[str, torch.Tensor], int, float, np.ndarray | None, np.ndarray | None]:
    seed_everything(seed)
    model = PawpularityViT(repo_id=VISION_BACKBONE_REPO, pretrained=True, dropout=0.2).to(device)
    train_ds = CachedImageDataset(images, train_idx, paw_targets, diag_targets)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)

    val_loader = None
    if val_idx is not None:
        val_ds = CachedImageDataset(images, val_idx, paw_targets, diag_targets)
        val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=0)

    opt, sched = build_optimizer_and_scheduler(
        model, epochs=epochs, steps_per_epoch=len(train_loader),
        backbone_lr=backbone_lr, head_lr=head_lr, weight_decay=0.05,
    )

    best_rmse = 1e9
    best_epoch = epochs
    best_state: dict[str, torch.Tensor] | None = None
    best_val_paw: np.ndarray | None = None
    best_val_diag: np.ndarray | None = None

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

        if val_loader is not None and val_idx is not None:
            vp, vd = predict_loader(model, val_loader, device, mean, std, tta=True)
            rmse = float(root_mean_squared_error(paw_targets[val_idx], vp))
            aucs = []
            for j in range(12):
                yt = (diag_targets[val_idx, j] > 0.5).astype(int)
                if len(np.unique(yt)) == 2:
                    aucs.append(float(roc_auc_score(yt, vd[:, j])))
            mean_auc = float(np.mean(aucs)) if aucs else 0.0
            dt = time.perf_counter() - t_ep
            marker = ""
            if rmse < best_rmse:
                best_rmse = rmse
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val_paw = vp
                best_val_diag = vd
                marker = " *"
            print(
                f"[{tag}] ep={ep}/{epochs} loss={tr_loss/max(1,n_batches):.4f} "
                f"val_rmse={rmse:.4f} diag_auc={mean_auc:.4f} ({dt:.1f}s){marker}",
                flush=True,
            )
        else:
            dt = time.perf_counter() - t_ep
            print(f"[{tag}] ep={ep}/{epochs} loss={tr_loss/max(1,n_batches):.4f} ({dt:.1f}s)", flush=True)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = ep

    assert best_state is not None
    return best_state, best_epoch, best_rmse, best_val_paw, best_val_diag


def main() -> int:
    ap = argparse.ArgumentParser(description="Train 5-fold Pawpularity ViT-Tiny + self-distilled student.")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--backbone-lr", type=float, default=1.2e-4)
    ap.add_argument("--head-lr", type=float, default=1.0e-3)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    # Genuine within-fold derangement for SwapGuard (evaluating real model on permuted input images)
    perm = eval_gate.get_within_fold_derangement(folds, seed=2026)

    oof_paw = np.zeros(n, dtype=np.float32)
    oof_paw_swapped = np.zeros(n, dtype=np.float32)
    oof_diag = np.zeros((n, len(PAWPULARITY_DIAG_COLS)), dtype=np.float32)
    best_epochs: list[int] = []
    fold_rmses: list[float] = []

    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]
        state, best_ep, best_rmse, vp, vd = train_one_model(
            images=images,
            train_idx=tr_idx,
            val_idx=va_idx,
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
        assert vp is not None and vd is not None
        oof_paw[va_idx] = vp
        oof_diag[va_idx] = vd
        best_epochs.append(best_ep)
        fold_rmses.append(best_rmse)

        # Genuine SwapGuard inference: pass deranged validation images through the trained fold model
        swapped_idx = perm[va_idx]
        swap_ds = CachedImageDataset(images, swapped_idx, y_paw, y_diag)
        swap_loader = DataLoader(swap_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=0)
        model = PawpularityViT(repo_id=VISION_BACKBONE_REPO, pretrained=False, dropout=0.2).to(device)
        model.load_state_dict(state)
        sp, _ = predict_loader(model, swap_loader, device, mean, std, tta=False)
        oof_paw_swapped[va_idx] = sp

        if f == 0:
            torch.save(state, WORK_DIR / "pawpularity_fold0.pt")

    # Assemble OOF dataframe matching eval/eval_gate.py exact schema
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

    oof_path = WORK_DIR / "oof_pawpularity.parquet"
    oof_df.to_parquet(oof_path, index=False)

    overall_rmse = float(root_mean_squared_error(y_paw, oof_paw))
    print(f"\n[train_pawpularity] 5-Fold OOF RMSE={overall_rmse:.5f} | fold_rmses={[round(x,4) for x in fold_rmses]} | best_epochs={best_epochs}")

    # Train single self-distilled full-data production student (70% GT + 30% OOF soft targets)
    student_epochs = int(round(float(np.median(best_epochs))))
    student_epochs = max(4, min(student_epochs, args.epochs))
    soft_paw = (0.70 * y_paw + 0.30 * oof_paw).astype(np.float32)
    soft_diag = (0.80 * y_diag + 0.20 * oof_diag).astype(np.float32)
    all_idx = np.arange(n, dtype=int)
    print(f"[train_pawpularity] Training full-data self-distilled student for {student_epochs} epochs...")
    student_state, _, _, _, _ = train_one_model(
        images=images,
        train_idx=all_idx,
        val_idx=None,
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
        "oof_rmse": round(overall_rmse, 5),
        "fold_rmses": [round(x, 5) for x in fold_rmses],
        "best_epochs": best_epochs,
        "student_epochs": student_epochs,
        "wall_s": round(wall_s, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "oof_path": str(oof_path),
        "student_pt": str(student_pt),
    }
    (WORK_DIR / "pawpularity_train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train_pawpularity] Done in {wall_s:.1f}s (peak_vram={peak_vram_mb:.1f} MiB). Saved {student_pt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
