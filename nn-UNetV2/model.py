"""MONAI nn-UNetV2-style (DynUNet) classifier for pCR prediction.

Uses a DynUNet backbone (inspired by nn-UNet v2) and converts segmentation
features into a global embedding for binary classification.
"""
from typing import Tuple

import torch
import torch.nn as nn
from monai.networks.nets import DynUNet

from config import Config


def unwrap_compiled_network(network: torch.nn.Module) -> torch.nn.Module:
    """Mirror reference helper for torch.compile-wrapped modules."""
    return getattr(network, "_orig_mod", network)


def load_pretrained_network_weights(network: torch.nn.Module, checkpoint_path: str) -> None:
    """Load MAIA-style or plain checkpoints into the underlying network."""
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    target_network = unwrap_compiled_network(network)

    if isinstance(ckpt, dict) and "network_weights" in ckpt:
        target_network.load_state_dict(ckpt["network_weights"], strict=False)
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        target_network.load_state_dict(ckpt["state_dict"], strict=False)
    else:
        target_network.load_state_dict(ckpt, strict=False)


def _highest_resolution_output(x: torch.Tensor | tuple | list) -> torch.Tensor:
    """Handle optional deep-supervision outputs defensively.

    MONAI DynUNet deep-supervision ordering is fine->coarse,
    so the highest-resolution output is at index 0 (FIRST element).
    
    Reference: MONAI DynUNet returns [finest, ..., coarsest] when
    deep_supervision=True. See reference.py.txt first_deep_supervision_output.
    """
    if isinstance(x, (list, tuple)):
        return x[0]  # FIRST element = highest resolution (CRITICAL FIX)

    # Some deep-supervision paths may stack outputs as [B, S, C, D, H, W].
    if torch.is_tensor(x) and x.ndim == 6:
        return x[:, 0]  # FIRST supervision level = highest resolution

    return x


class NNUNetV2Classifier(nn.Module):
    """DynUNet backbone + global pooling + MLP head for pCR classification."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        self.backbone = DynUNet(
            spatial_dims=int(cfg.spatial_dims),
            in_channels=int(cfg.n_input_channels),
            out_channels=int(cfg.nnunet_out_channels),
            kernel_size=tuple(cfg.nnunet_kernel_size),
            strides=tuple(cfg.nnunet_strides),
            upsample_kernel_size=tuple(cfg.nnunet_strides[1:]),
            filters=tuple(cfg.nnunet_filters),
            norm_name=("INSTANCE", {"affine": True}),
            deep_supervision=bool(cfg.nnunet_deep_supervision),
            res_block=bool(cfg.nnunet_res_block),
        )

        self.pool = nn.AdaptiveAvgPool3d(1)
        self.embedding_dim = int(cfg.nnunet_out_channels)

        self.head = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(self.embedding_dim, cfg.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, 1),
        )

        if getattr(cfg, "pretrained_model", None):
            load_pretrained_network_weights(self.backbone, str(cfg.pretrained_model))

    def forward_embedding(self, x: torch.Tensor) -> torch.Tensor:
        feat_map = _highest_resolution_output(self.backbone(x))
        if feat_map.ndim != 5:
            raise ValueError(f"Expected 5D DynUNet output, got {feat_map.shape}")
        return self.pool(feat_map).flatten(1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.forward_embedding(x)
        logit = self.head(emb)
        return logit, emb.detach()


def build_model(cfg: Config) -> NNUNetV2Classifier:
    """Create model and move it to the configured device."""
    model = NNUNetV2Classifier(cfg)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model: MONAI DynUNet (nn-UNetV2-style) + classifier head  ({n_params:,} trainable params)")
    print(f"  Input:  ({cfg.n_input_channels}, Z, Y, X)  full min-crop at 1mm iso")
    print(f"  Embedding: {model.embedding_dim}-d")
    print(f"  Device: {device}")

    return model


def get_loss_fn(labels: dict, cfg: Config) -> nn.BCEWithLogitsLoss:
    """
    Weighted BCE loss to handle class imbalance.

    Kept for compatibility with scripts that call model.get_loss_fn directly.
    trainer_v2 currently uses ClassBalancedFocalLoss.
    """
    n_pos = sum(1 for v in labels.values() if v == 1)
    n_neg = sum(1 for v in labels.values() if v == 0)
    if n_pos == 0 or n_neg == 0:
        print("  WARNING: single-class labels, using unweighted BCE")
        return nn.BCEWithLogitsLoss()

    pos_weight = torch.tensor([n_neg / n_pos])
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    pos_weight = pos_weight.to(device)

    print(
        f"  Loss: BCEWithLogitsLoss  (pos_weight={n_neg / n_pos:.2f}, "
        f"pCR+={n_pos}, pCR-={n_neg})"
    )
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)


# Compatibility alias so trainer_v2.py's
# `from model import ResNet18Classifier, build_model` works unchanged.
ResNet18Classifier = NNUNetV2Classifier
