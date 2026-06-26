"""
3D ResNet18 classifier for pCR prediction  (Step 6 of the pipeline).

Architecture:
    MONAI ResNet18 (spatial_dims=3, n_input_channels=4)
      → Global Average Pool → 512-d embedding
      → Dropout → Linear(512→128) → ReLU → Dropout → Linear(128→1)

The encoder outputs a 512-d embedding that can be extracted for
downstream analysis (Step 8: linear probe on embeddings).
"""
import torch
import torch.nn as nn
from typing import Tuple

from monai.networks.nets import resnet18

from config import Config


def _pick_group_count(num_channels: int, max_groups: int = 8) -> int:
    """Pick the largest valid GroupNorm group count up to max_groups."""
    upper = max(1, min(int(max_groups), int(num_channels)))
    for groups in range(upper, 0, -1):
        if num_channels % groups == 0:
            return groups
    return 1


def _replace_bn3d_with_gn(module: nn.Module, max_groups: int = 8) -> int:
    """Recursively replace BatchNorm3d layers with GroupNorm."""
    replaced = 0
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm3d):
            groups = _pick_group_count(child.num_features, max_groups=max_groups)
            gn = nn.GroupNorm(
                num_groups=groups,
                num_channels=child.num_features,
                eps=child.eps,
                affine=child.affine,
            )
            setattr(module, name, gn)
            replaced += 1
        else:
            replaced += _replace_bn3d_with_gn(child, max_groups=max_groups)
    return replaced


class ResNet18Classifier(nn.Module):
    """
    3D ResNet18 encoder + classifier head for binary pCR prediction.

    Parameters
    ----------
    cfg : Config
        Pipeline configuration (channels, dims, dropout, etc.).
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        # ── Encoder: MONAI 3D ResNet18 ──────────────────────────────
        self.encoder = resnet18(
            pretrained=False,
            spatial_dims=3,
            n_input_channels=cfg.n_input_channels,
            num_classes=1,
        )
        gn_max_groups = int(getattr(cfg, "group_norm_groups", 8))
        self._bn_to_gn_replaced = _replace_bn3d_with_gn(
            self.encoder,
            max_groups=gn_max_groups,
        )
        self._gn_max_groups = gn_max_groups

        # Read the true feature dimension from the fc layer BEFORE replacing it.
        # ResNet18 produces 512-d features, but deriving it here guards against
        # any MONAI version that might differ.
        feat_dim = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity()
        self.embedding_dim = feat_dim

        # ── Classifier head ─────────────────────────────────────────
        self.head = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(feat_dim, cfg.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, 1),
        )

    def forward_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract the embedding (penultimate representation).

        Parameters
        ----------
        x : (B, C, Z, Y, X)

        Returns
        -------
        embedding : (B, feat_dim)
        """
        return self.encoder(x)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Full forward pass: encoder → embedding → logit.

        Parameters
        ----------
        x : (B, C, Z, Y, X)

        Returns
        -------
        logit     : (B, 1)  – raw logit (apply sigmoid for probability)
        embedding : (B, feat_dim) – detached embedding for analysis
        """
        emb = self.forward_embedding(x)  # (B, 512)
        logit = self.head(emb)            # (B, 1)
        return logit, emb.detach()        # detach embedding to save memory


def build_model(cfg: Config) -> ResNet18Classifier:
    """Create model and move to device."""
    model = ResNet18Classifier(cfg)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Parameter count
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model: 3D ResNet18 + head  ({n_params:,} trainable params)")
    print(f"  Input:  ({cfg.n_input_channels}, Z, Y, X)  full min-crop at 1mm iso")
    print(
        "  Normalization: GroupNorm "
        f"(replaced {model._bn_to_gn_replaced} BatchNorm3d layers, "
        f"max_groups={model._gn_max_groups})"
    )
    print(f"  Embedding: {model.embedding_dim}-d")
    print(f"  Device: {device}")

    return model


def get_loss_fn(labels: dict, cfg: Config) -> nn.BCEWithLogitsLoss:
    """
    Weighted BCE loss to handle class imbalance.

    pos_weight = n_neg / n_pos  (upweights the minority class).
    """
    n_pos = sum(1 for v in labels.values() if v == 1)
    n_neg = sum(1 for v in labels.values() if v == 0)
    if n_pos == 0 or n_neg == 0:
        print("  WARNING: single-class labels, using unweighted BCE")
        return nn.BCEWithLogitsLoss()

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)

    print(f"  Loss: BCEWithLogitsLoss  (pos_weight={n_neg/n_pos:.2f}, "
          f"pCR+={n_pos}, pCR-={n_neg})")
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
