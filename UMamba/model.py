"""
3D UMamba classifier for pCR prediction.

Adapted from the reference segmentation UMamba UNet (UMamba/umamba.py.txt):
  - Preserved `SSMBlock`, `UMambaBlock`, `ResidualBlock` modules verbatim.
  - Dropped the segmentation decoder; the deepest feature map is
    global-average-pooled and fed into a small MLP head for binary pCR logit.

Architecture:
  Stem: Conv3d(4 -> init_filters, 3x3x3, stride=2) + InstanceNorm3d + LeakyReLU
  Encoder: 4 UMamba stages at progressively downsampled resolutions.
           Downsampling convs are applied *between* stages (UNet-style)
           instead of before every stage.
  Pooling: AdaptiveAvgPool3d(1) -> embedding dim = init_filters * 8
  Head: Dropout -> Linear -> ReLU -> Dropout -> Linear(1)

Public API matches `model.ResNet18Classifier` so trainer_v2.py works
unchanged after a `sys.modules["model"] = UMamba.model` patch.
"""
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


# ======================================================================
#  UMamba core blocks (lifted verbatim from UMamba/umamba.py.txt)
# ======================================================================

class SSMBlock(nn.Module):
    """Simple placeholder for the SSM (Mamba-like block)."""

    def __init__(self, dim: int):
        super().__init__()
        self.linear1 = nn.Linear(dim, dim)
        self.linear2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        return self.linear2(F.silu(self.linear1(x)))


class UMambaBlock(nn.Module):
    """UMamba block: residual 3D conv stem + 1D-SSM/Conv1d token mixer."""

    def __init__(self, in_channels: int, hidden_channels: int):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.conv_res1 = nn.Sequential(
            nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.InstanceNorm3d(in_channels),
            nn.LeakyReLU(),
        )
        self.conv_res2 = nn.Sequential(
            nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.InstanceNorm3d(in_channels),
            nn.LeakyReLU(),
        )

        # LayerNorm is applied BEFORE linear1, so it normalises the
        # in_channels-dim token stream.  Use in_channels, not hidden_channels
        # (this matches the intent of the original file and avoids shape
        # mismatch when in_channels != hidden_channels).
        self.layernorm = nn.LayerNorm(in_channels)
        self.linear1 = nn.Linear(in_channels, hidden_channels)
        self.linear2 = nn.Linear(hidden_channels, in_channels)
        self.conv1d = nn.Conv1d(hidden_channels, hidden_channels, kernel_size=3, padding=1)
        self.ssm = SSMBlock(hidden_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W, D)
        residual = x
        x = self.conv_res1(x)
        x = self.conv_res2(x) + residual

        B, C, H, W, D = x.shape
        x_flat = x.view(B, C, -1).permute(0, 2, 1)  # (B, L, C)
        x_norm = self.layernorm(x_flat)
        x_proj = self.linear1(x_norm)

        x_silu = F.silu(x_proj)
        x_ssm = self.ssm(x_silu)
        x_conv1d = self.conv1d(x_proj.permute(0, 2, 1)).permute(0, 2, 1)

        x_combined = F.silu(x_conv1d) * F.silu(x_ssm)
        x_out = self.linear2(x_combined)
        x_out = x_out.permute(0, 2, 1).view(B, C, H, W, D)

        return x + x_out  # Residual connection


class ResidualBlock3D(nn.Module):
    """Conv-BN-ReLU residual block kept for parity with the reference file."""

    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(channels),
            nn.ReLU(),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.block(x))


# ======================================================================
#  UMamba classification encoder (replaces the segmentation UNet decoder)
# ======================================================================

class UMambaEncoder(nn.Module):
    """4-stage UMamba encoder; output is the deepest feature map."""

    def __init__(
        self,
        in_channels: int,
        init_filters: int,
        blocks_down: Tuple[int, int, int, int],
        hidden_dim: int,
    ):
        super().__init__()
        self.channels_per_stage: List[int] = [
            init_filters * (2 ** i) for i in range(len(blocks_down))
        ]

        # Stem: project n_input_channels (4) into the first stage width and
        # perform the first spatial downsample so stage-0 token lengths are
        # tractable for full min-crop tensors.
        self.stem = nn.Sequential(
            nn.Conv3d(
                in_channels,
                self.channels_per_stage[0],
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.InstanceNorm3d(self.channels_per_stage[0]),
            nn.LeakyReLU(),
        )

        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        for i, n_blocks in enumerate(blocks_down):
            ch = self.channels_per_stage[i]

            # Preserve config-provided hidden_dim as a minimum width, but do
            # not bottleneck deeper stages (e.g., 256 -> 64 -> 256).
            stage_hidden = max(int(hidden_dim), int(ch))
            blocks = [UMambaBlock(ch, stage_hidden) for _ in range(max(1, int(n_blocks)))]
            self.stages.append(nn.Sequential(*blocks))

            # UNet-style downsample between stages.
            if i < len(blocks_down) - 1:
                next_ch = self.channels_per_stage[i + 1]
                self.downsamples.append(
                    nn.Sequential(
                        nn.Conv3d(
                            ch,
                            next_ch,
                            kernel_size=3,
                            stride=2,
                            padding=1,
                            bias=False,
                        ),
                        nn.InstanceNorm3d(next_ch),
                        nn.LeakyReLU(),
                    )
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i < len(self.downsamples):
                x = self.downsamples[i](x)
        return x


class UMambaClassifier(nn.Module):
    """UMamba encoder + global-pool + MLP head for binary pCR prediction."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        self.encoder = UMambaEncoder(
            in_channels=int(cfg.n_input_channels),
            init_filters=int(getattr(cfg, "umamba_init_filters", 32)),
            blocks_down=tuple(getattr(cfg, "umamba_blocks_down", (1, 2, 2, 4))),
            hidden_dim=int(getattr(cfg, "umamba_hidden_dim", 64)),
        )

        self.pool = nn.AdaptiveAvgPool3d(1)
        self.embedding_dim = int(self.encoder.channels_per_stage[-1])

        self.head = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(self.embedding_dim, cfg.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward_embedding(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(x)         # (B, C, Z, Y, X)
        emb = self.pool(feats).flatten(1)  # (B, C)
        return emb

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.forward_embedding(x)
        logit = self.head(emb)              # (B, 1)
        return logit, emb.detach()          # detach embedding to save memory


def build_model(cfg: Config) -> UMambaClassifier:
    """Create model and move it to the configured device."""
    model = UMambaClassifier(cfg)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model: 3D UMamba + head  ({n_params:,} trainable params)")
    print(f"  Input:  ({cfg.n_input_channels}, Z, Y, X)  full min-crop at 1mm iso")
    print(f"  Stages: {model.encoder.channels_per_stage}")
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
# `from model import ResNet18Classifier, build_model` works unchanged when
# sys.modules["model"] is patched to this module.
ResNet18Classifier = UMambaClassifier
