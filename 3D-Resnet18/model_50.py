"""
3D ResNet50 classifier for pCR prediction (Step 6 of the pipeline).

Architecture:
    MONAI ResNet50 (spatial_dims=3, n_input_channels=cfg.n_input_channels)
      -> Global Average Pool -> ResNet50 embedding
      -> Dropout -> Linear(feat_dim -> hidden_dim) -> ReLU
      -> Dropout -> Linear(hidden_dim -> 1)

The encoder feature dimension is read from the MONAI ResNet50 fc layer before
replacing it with Identity. For standard ResNet50, this is typically 2048, but
it is intentionally derived at runtime to avoid hard-coding MONAI internals.
"""
from typing import Tuple

import torch
import torch.nn as nn
from monai.networks.nets import resnet50

from config import Config


class ResNet50Classifier(nn.Module):
    """
    3D ResNet50 encoder + classifier head for binary pCR prediction.

    Parameters
    ----------
    cfg : Config
        Pipeline configuration (channels, dims, dropout, etc.).
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        # Encoder: MONAI 3D ResNet50.
        self.encoder = resnet50(
            pretrained=False,
            spatial_dims=3,
            n_input_channels=cfg.n_input_channels,
            num_classes=1,
        )

        # Read the true feature dimension from the fc layer BEFORE replacing it.
        # ResNet50 typically produces 2048-d features, but deriving it here
        # guards against MONAI version differences.
        feat_dim = self.encoder.fc.in_features
        self.embedding_dim = feat_dim
        self.encoder.fc = nn.Identity()

        # Classifier head.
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

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Full forward pass: encoder -> embedding -> logit.

        Parameters
        ----------
        x : (B, C, Z, Y, X)

        Returns
        -------
        logit     : (B, 1)        raw logit (apply sigmoid for probability)
        embedding : (B, feat_dim) detached embedding for analysis
        """
        emb = self.forward_embedding(x)  # (B, feat_dim)
        logit = self.head(emb)           # (B, 1)
        return logit, emb.detach()       # detach embedding to save memory


def build_model(cfg: Config) -> ResNet50Classifier:
    """Create model and move it to the configured device."""
    model = ResNet50Classifier(cfg)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Parameter count.
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model: 3D ResNet50 + head  ({n_params:,} trainable params)")
    print(
        f"  Input:  ({cfg.n_input_channels}, {cfg.roi_size[0]}, "
        f"{cfg.roi_size[1]}, {cfg.roi_size[2]})"
    )
    print(f"  Embedding: {model.embedding_dim}-d")
    print(f"  Device: {device}")

    return model


def get_loss_fn(labels: dict, cfg: Config) -> nn.BCEWithLogitsLoss:
    """
    Weighted BCE loss to handle class imbalance.

    pos_weight = n_neg / n_pos (upweights the minority class).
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


# Compatibility alias so trainer_v2.py's `from model import ResNet18Classifier`
# works unchanged when sys.modules['model'] is patched to this module.
ResNet18Classifier = ResNet50Classifier
