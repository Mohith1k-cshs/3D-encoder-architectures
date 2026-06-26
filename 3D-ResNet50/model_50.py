"""
3D ResNet50 classifier for pCR prediction.

HPC note:
  This variant is used with variable-size full min-crop cached tensors
  (pad_collate_fn in trainer_v2), so no fixed roi_size is assumed.
"""
from typing import Tuple

import torch
import torch.nn as nn
import torch.utils.checkpoint as cp
from monai.networks.nets import resnet50

from config import Config


class ResNet50Classifier(nn.Module):
    """3D ResNet50 encoder + classifier head for binary pCR prediction."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        # IMPORTANT: keep checkpointing OFF by default.
        # Checkpointing re-runs BN-containing blocks during backward, which can
        # distort BatchNorm running statistics and hurt training stability.
        # It can be enabled explicitly via cfg.use_gradient_checkpointing=True
        # if memory pressure requires it.
        self.use_gradient_checkpointing = bool(
            getattr(cfg, "use_gradient_checkpointing", False)
        )

        self.encoder = resnet50(
            pretrained=False,
            spatial_dims=3,
            n_input_channels=cfg.n_input_channels,
            num_classes=1,
        )

        feat_dim = self.encoder.fc.in_features
        self.embedding_dim = feat_dim
        self.encoder.fc = nn.Identity()

        self.head = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(feat_dim, cfg.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, 1),
        )

    def _forward_embedding_checkpointed(self, x: torch.Tensor) -> torch.Tensor:
        """ResNet50 encoder forward with checkpointing on heavy stages."""
        e = self.encoder

        x = e.conv1(x)
        x = e.bn1(x)
        x = e.act(x)
        x = e.maxpool(x)

        def _run(layer, inp):
            return cp.checkpoint(layer, inp, use_reentrant=False)

        x = _run(e.layer1, x)
        x = _run(e.layer2, x)
        x = _run(e.layer3, x)
        x = _run(e.layer4, x)

        x = e.avgpool(x)
        x = torch.flatten(x, 1)
        x = e.fc(x)
        return x

    def forward_embedding(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.use_gradient_checkpointing:
            return self._forward_embedding_checkpointed(x)
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.forward_embedding(x)
        logit = self.head(emb)
        return logit, emb.detach()


def build_model(cfg: Config) -> ResNet50Classifier:
    """Create model and move it to the configured device."""
    model = ResNet50Classifier(cfg)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model: 3D ResNet50 + head  ({n_params:,} trainable params)")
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
# `from model import ResNet18Classifier` works via sys.modules patch.
ResNet18Classifier = ResNet50Classifier
