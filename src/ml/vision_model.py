"""Compact multi-task ViT-Tiny vision model for Pawpularity, 12 diagnostics, and L2 embeddings.

License: WinKawaks/vit-tiny-patch16-224 is Apache-2.0 (AugReg ViT-Tiny pretrained on ImageNet-21k/1k).
Input contract (MODEL_CONTRACT.md):
  - pixel_values: float32 [B, 3, 224, 224], RGB ImageNet-normalized (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
Outputs:
  - pawpularity: float32 [B, 1], clamped/sigmoid-scaled [0, 100]
  - diagnostics_logits: float32 [B, 12], raw logits for Subject Focus..Blur
  - embedding: float32 [B, 64], L2-normalized visual embedding for Shelter-Twin cosine matching
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoConfig, ViTModel

from ml.config import IMAGENET_MEAN, IMAGENET_STD, VISION_BACKBONE_REPO, VISION_EMBED_DIM


class PawpularityViT(nn.Module):
    def __init__(
        self,
        repo_id: str = VISION_BACKBONE_REPO,
        pretrained: bool = True,
        embed_dim: int = VISION_EMBED_DIM,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.repo_id = repo_id
        self.embed_dim = embed_dim

        if pretrained:
            try:
                self.backbone = ViTModel.from_pretrained(repo_id, add_pooling_layer=False, local_files_only=True)
            except Exception:
                self.backbone = ViTModel.from_pretrained(repo_id, add_pooling_layer=False)
        else:
            try:
                cfg = AutoConfig.from_pretrained(repo_id, local_files_only=True)
            except Exception:
                cfg = AutoConfig.from_pretrained(repo_id)
            self.backbone = ViTModel(cfg, add_pooling_layer=False)

        hidden_size = int(self.backbone.config.hidden_size)
        pooled_dim = hidden_size * 2  # CLS + mean patch tokens

        # Buffers to map ImageNet-normalized contract input -> ViT [-1, 1] input cleanly inside ONNX graph
        self.register_buffer("im_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))

        self.pool_norm = nn.LayerNorm(pooled_dim)
        self.paw_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(pooled_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, 1),
        )
        self.diag_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(pooled_dim, 128),
            nn.GELU(),
            nn.Linear(128, 12),
        )
        self.emb_head = nn.Sequential(
            nn.Linear(pooled_dim, embed_dim),
        )
        # Auxiliary training-only heads to align the 64-d L2 embedding with pet appeal & framing
        self.aux_emb_paw = nn.Linear(embed_dim, 1)
        self.aux_emb_diag = nn.Linear(embed_dim, 12)

    def _encode(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # ImageNet-normalized -> [0, 1] -> [-1, 1] expected by ViT-Tiny
        x = (pixel_values * self.im_std + self.im_mean - 0.5) * 2.0
        hidden = self.backbone(pixel_values=x).last_hidden_state
        cls_tok = hidden[:, 0, :]
        patch_mean = hidden[:, 1:, :].mean(dim=1)
        pooled = self.pool_norm(torch.cat([cls_tok, patch_mean], dim=-1))
        emb_raw = self.emb_head(pooled)
        emb = emb_raw / (torch.norm(emb_raw, p=2, dim=-1, keepdim=True) + 1e-8)
        return pooled, emb

    def forward_train(
        self, pixel_values: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled, emb = self._encode(pixel_values)
        paw_logit = self.paw_head(pooled)
        diag_logits = self.diag_head(pooled)
        aux_paw_logit = self.aux_emb_paw(emb)
        aux_diag_logits = self.aux_emb_diag(emb)
        return paw_logit, diag_logits, emb, aux_paw_logit, aux_diag_logits

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Production inference forward matching MODEL_CONTRACT.md exact outputs."""
        pooled, emb = self._encode(pixel_values)
        pawpularity = torch.sigmoid(self.paw_head(pooled)) * 100.0
        diagnostics_logits = self.diag_head(pooled)
        return pawpularity, diagnostics_logits, emb
