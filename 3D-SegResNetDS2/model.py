"""
3D SegResNetDS2-style classifier for pCR prediction.

Implements a shared encoder with two decoder branches (point/label), then:
  - global pool each enabled branch output
  - concatenate pooled branch features
  - MLP head -> binary pCR logit

Uses MONAI normalization layer factory with BatchNorm3d.
"""
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from monai.networks.layers.utils import get_norm_layer
except ModuleNotFoundError:
    get_norm_layer = None

from config import Config


def _make_batch_norm(channels: int) -> nn.Module:
    if get_norm_layer is None:
        return nn.BatchNorm3d(channels, eps=1e-5, momentum=0.1, affine=True)
    return get_norm_layer(
        name=("batch", {"eps": 1e-5, "momentum": 0.1, "affine": True}),
        spatial_dims=3,
        channels=channels,
    )


def _match_spatial(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if x.shape[2:] == ref.shape[2:]:
        return x

    return F.interpolate(
        x,
        size=ref.shape[2:],
        mode="trilinear",
        align_corners=False,
    )


class ResidualBlock3D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
            _make_batch_norm(channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
            _make_batch_norm(channels),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class DecoderBranch3D(nn.Module):
    def __init__(self, channels_per_stage: List[int], out_channels: int):
        super().__init__()
        # channels_per_stage: low->high resolution, e.g. [32, 64, 128, 256]
        rev = channels_per_stage[::-1]

        up_layers = []
        fuse_layers = []
        for i in range(len(rev) - 1):
            in_ch = rev[i]
            out_ch = rev[i + 1]
            up_layers.append(
                nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2, bias=False)
            )
            fuse_layers.append(
                nn.Sequential(
                    nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                    _make_batch_norm(out_ch),
                    nn.ReLU(inplace=True),
                )
            )

        self.up_layers = nn.ModuleList(up_layers)
        self.fuse_layers = nn.ModuleList(fuse_layers)
        self.out_proj = nn.Conv3d(channels_per_stage[0], out_channels, kernel_size=1)

    def forward(self, deepest: torch.Tensor, skips: List[torch.Tensor]) -> torch.Tensor:
        # skips expected high->low order excluding deepest, e.g. [128,64,32]
        x = deepest
        for i, (up, fuse) in enumerate(zip(self.up_layers, self.fuse_layers)):
            x = up(x)
            skip = skips[i]
            x = _match_spatial(x, skip)
            x = x + skip
            x = fuse(x)
        return self.out_proj(x)


class SegResNetDS2Backbone(nn.Module):
    """Shared encoder + dual decoders (point and label branches)."""

    def __init__(
        self,
        in_channels: int,
        init_filters: int,
        blocks_down: Tuple[int, int, int, int],
        out_channels: int,
    ):
        super().__init__()
        self.channels_per_stage = [init_filters * (2 ** i) for i in range(len(blocks_down))]

        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, self.channels_per_stage[0], kernel_size=3, padding=1, bias=False),
            _make_batch_norm(self.channels_per_stage[0]),
            nn.ReLU(inplace=True),
        )

        self.downsamples = nn.ModuleList()
        self.stages = nn.ModuleList()

        for i, n_blocks in enumerate(blocks_down):
            ch = self.channels_per_stage[i]

            if i == 0:
                self.downsamples.append(nn.Identity())
            else:
                prev_ch = self.channels_per_stage[i - 1]
                self.downsamples.append(
                    nn.Sequential(
                        nn.Conv3d(prev_ch, ch, kernel_size=3, stride=2, padding=1, bias=False),
                        _make_batch_norm(ch),
                        nn.ReLU(inplace=True),
                    )
                )

            blocks = [ResidualBlock3D(ch) for _ in range(max(1, int(n_blocks)))]
            self.stages.append(nn.Sequential(*blocks))

        self.point_decoder = DecoderBranch3D(self.channels_per_stage, out_channels)
        self.label_decoder = DecoderBranch3D(self.channels_per_stage, out_channels)

    def forward(
        self,
        x: torch.Tensor,
        with_point: bool = True,
        with_label: bool = True,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        x = self.stem(x)

        feats = []
        for down, stage in zip(self.downsamples, self.stages):
            x = stage(down(x))
            feats.append(x)

        deepest = feats[-1]
        skips = feats[:-1][::-1]  # high->low resolution

        point_out = self.point_decoder(deepest, skips) if with_point else None
        label_out = self.label_decoder(deepest, skips) if with_label else None
        return point_out, label_out


class SegResNetDS2Classifier(nn.Module):
    """SegResNetDS2-style dual-branch encoder + MLP head for binary pCR prediction."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        self.use_point_branch = bool(getattr(cfg, "use_point_branch", True))
        self.use_label_branch = bool(getattr(cfg, "use_label_branch", True))
        if not (self.use_point_branch or self.use_label_branch):
            raise ValueError("At least one branch must be enabled for SegResNetDS2.")

        self.backbone = SegResNetDS2Backbone(
            in_channels=int(cfg.n_input_channels),
            init_filters=int(getattr(cfg, "segresnet_init_filters", 32)),
            blocks_down=tuple(getattr(cfg, "segresnet_blocks_down", (1, 2, 2, 4))),
            out_channels=int(getattr(cfg, "segresnet_out_channels", 2)),
        )

        self.pool = nn.AdaptiveAvgPool3d(1)

        branch_out_channels = int(getattr(cfg, "segresnet_out_channels", 2))
        n_branches = int(self.use_point_branch) + int(self.use_label_branch)
        self.embedding_dim = branch_out_channels * n_branches

        self.head = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(self.embedding_dim, cfg.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, 1),
        )

    def _branch_to_tensor(self, branch_output) -> Optional[torch.Tensor]:
        if branch_output is None:
            return None
        if not isinstance(branch_output, torch.Tensor):
            raise TypeError(f"Unsupported branch output type: {type(branch_output)}")
        if branch_output.ndim != 5:
            raise ValueError(f"Expected branch output to be 5D, got {branch_output.shape}")
        return branch_output

    def forward_embedding(self, x: torch.Tensor) -> torch.Tensor:
        point_out, label_out = self.backbone(
            x,
            with_point=self.use_point_branch,
            with_label=self.use_label_branch,
        )

        feats = []

        point_t = self._branch_to_tensor(point_out)
        if self.use_point_branch and point_t is not None:
            feats.append(self.pool(point_t).flatten(1))

        label_t = self._branch_to_tensor(label_out)
        if self.use_label_branch and label_t is not None:
            feats.append(self.pool(label_t).flatten(1))

        if len(feats) == 0:
            raise RuntimeError("No valid branch outputs available for embedding.")

        return torch.cat(feats, dim=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.forward_embedding(x)
        logit = self.head(emb)
        return logit, emb.detach()


def build_model(cfg: Config) -> SegResNetDS2Classifier:
    """Create model and move it to the configured device."""
    model = SegResNetDS2Classifier(cfg)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model: 3D SegResNetDS2-style (PyTorch) + dual-branch head  ({n_params:,} trainable params)")
    print(f"  Input:  ({cfg.n_input_channels}, Z, Y, X)  full min-crop at 1mm iso")
    print(f"  Branches: point={model.use_point_branch}, label={model.use_label_branch}")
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
ResNet18Classifier = SegResNetDS2Classifier
