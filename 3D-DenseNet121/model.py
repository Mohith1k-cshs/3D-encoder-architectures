"""
3D DenseNet-121 classifier for pCR prediction (Step 6 of the pipeline).

Architecture:
    MONAI DenseNet121 (spatial_dims=3, in_channels=4, num_classes=1)
      → Global Average Pool → 1024-d embedding
      → Dropout → Linear(1024→256) → ReLU → Dropout → Linear(256→1)

The encoder outputs a 1024-d embedding that can be extracted for
downstream analysis (Step 8: linear probe on embeddings).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

from monai.networks.nets import densenet121

from config import Config


class DenseNet121Classifier(nn.Module):
    """
    3D DenseNet-121 encoder + classifier head for binary pCR prediction.

    Parameters
    ----------
    cfg : Config
        Pipeline configuration (channels, dims, dropout, etc.).
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.min_depth = 32

        # ── Encoder: MONAI 3D DenseNet121 ───────────────────────────
        # num_classes=1 gives a single-logit output; we replace the classifier
        # to extract the 1024-d embedding before the final logit.
        self.encoder = densenet121(
            pretrained=False,
            spatial_dims=3,
            in_channels=cfg.n_input_channels,
            out_channels=1,
        )
        # DenseNet121 feature dimension is always 1024 (DenseNet-121 anatomy).
        feat_dim = 1024
        self.embedding_dim = feat_dim
        # MONAI's DenseNet121 with out_channels=N uses a Sequential classifier
        # stored as "class_layers.out" (not "classifier"). We replace it with
        # Identity so forward() returns the pooled features (B, 1024).
        # Safe to call multiple times (idempotent).
        try:
            self.encoder.class_layers.out = nn.Identity()
        except AttributeError:
            pass  # older MONAI or different structure

        # ── Classifier head ──────────────────────────────────────────
        # Scale up hidden_dim proportionally to the larger embedding (1024 vs 512).
        hidden = cfg.hidden_dim * 2   # 128*2 = 256
        self.head = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(feat_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
            nn.Linear(hidden, 1),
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
        # DenseNet121 (3D) applies multiple stride-2 reductions along depth.
        # Guard against any upstream path producing shallow tensors.
        d = x.shape[2]
        if d < self.min_depth:
            pd = self.min_depth - d
            x = F.pad(x, (0, 0, 0, 0, pd // 2, pd - pd // 2))

        pooled = self.encoder(x)   # (B, 1024, 1, 1, 1) after avgpool
        return pooled.squeeze(-1).squeeze(-1)  # (B, 1024)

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
        emb = self.forward_embedding(x)   # (B, 1024)
        logit = self.head(emb)            # (B, 1)
        return logit, emb.detach()        # detach embedding to save memory


def build_model(cfg: Config) -> DenseNet121Classifier:
    """Create model and move to device."""
    model = DenseNet121Classifier(cfg)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Parameter count
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model: 3D DenseNet121 + head  ({n_params:,} trainable params)")
    print(f"  Input:  ({cfg.n_input_channels}, Z, Y, X)  full min-crop at 1mm iso")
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