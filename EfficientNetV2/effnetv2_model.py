"""
3D EfficientNetV2-S classifier for pCR prediction.

This is a clean 3D PyTorch port of the canonical EfficientNetV2-S
architecture [Tan & Le, 2021, arXiv:2104.00298], adapted from the
2D TensorFlow reference that previously occupied this file.  All
convolutional layers are 3D; the encoder is a stack of Fused-MBConv
(stages 0-2) and MBConv (stages 3-5) blocks, exactly matching the
official V2-S configuration (24M params).

Architecture:
    Stem3D (3x3x3 stride-2 Conv3d + BN + SiLU)
      -> 6 stages of MBConv/FusedMBConv blocks
      -> Head3D (1x1x1 Conv3d to 1280 + BN + SiLU + AdaptiveAvgPool3d)
      -> embedding (B, 1280)
      -> Dropout -> Linear(1280 -> 256) -> ReLU -> Dropout -> Linear(256 -> 1)

Input: (B, 4, Z, Y, X)   - the 4 channels are pre, early, late, FTV mask
Output:
    forward(x)         -> (logit (B, 1), embedding (B, 1280))
    forward_embedding(x)-> (B, 1280)
The public API matches 3D-Resnet18 / 3D-DenseNet121 / Squeeze-Exciation
so trainer.py can be reused unchanged with a sys.modules["model"] patch.

The 3D port is faithful to the 2D reference:
  * Fused-MBConv in stages 0-2  (expand_ratio=1 in stage 0, =4 in 1-2)
  * MBConv in stages 3-5       (expand_ratio=4 in stage 3, =6 in 4-5)
  * SE block (r=0.2) inside stages 3-5
  * No SE in stages 0-2 (matches TF config)
  * SiLU activation throughout
  * BatchNorm3d with standard momentum/eps
"""
from typing import Tuple, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


# ===================================================================
#  Reference block-arg specification (EfficientNetV2-S, hard-coded)
# ===================================================================
# Each entry:
#   kernel_size, expand_ratio, input_filters, output_filters,
#   num_repeat, strides, se_ratio, conv_type
#   conv_type = 0 -> MBConv (depthwise)
#   conv_type = 1 -> FusedMBConv
#
# Transcribed directly from the official EfficientNetV2-S config
# (Tan & Le 2021, effnetv2_configs.get_model_config("efficientnetv2-s")).
# -------------------------------------------------------------------
EFFICIENTNETV2_S_BLOCK_ARGS: List[dict] = [
    # Stage 0: Fused-MBConv, e=1, in=24,  out=24,  s=1, no SE, n=2
    dict(kernel_size=3, expand_ratio=1, input_filters=24,
         output_filters=24, num_repeat=2, strides=1,
         se_ratio=0.0, conv_type=1),
    # Stage 1: Fused-MBConv, e=4, in=24,  out=48,  s=2, no SE, n=4
    dict(kernel_size=3, expand_ratio=4, input_filters=24,
         output_filters=48, num_repeat=4, strides=2,
         se_ratio=0.0, conv_type=1),
    # Stage 2: Fused-MBConv, e=4, in=48,  out=64,  s=2, no SE, n=4
    dict(kernel_size=3, expand_ratio=4, input_filters=48,
         output_filters=64, num_repeat=4, strides=2,
         se_ratio=0.0, conv_type=1),
    # Stage 3: MBConv,       e=4, in=64,  out=128, s=2, SE r=0.2, n=6
    dict(kernel_size=3, expand_ratio=4, input_filters=64,
         output_filters=128, num_repeat=6, strides=2,
         se_ratio=0.2, conv_type=0),
    # Stage 4: MBConv,       e=6, in=128, out=160, s=1, SE r=0.2, n=9
    dict(kernel_size=3, expand_ratio=6, input_filters=128,
         output_filters=160, num_repeat=9, strides=1,
         se_ratio=0.2, conv_type=0),
    # Stage 5: MBConv,       e=6, in=160, out=256, s=2, SE r=0.2, n=15
    dict(kernel_size=3, expand_ratio=6, input_filters=160,
         output_filters=256, num_repeat=15, strides=2,
         se_ratio=0.2, conv_type=0),
]
EFFICIENTNETV2_S_FEATURE_DIM = 1280   # Head produces 1280-d embedding


# ===================================================================
#  3D Squeeze-and-Excitation
# ===================================================================

class SE3D(nn.Module):
    """3D Squeeze-and-Excitation block.

    z = GAP(F) -> Linear(C / r) -> ReLU -> Linear(C) -> Sigmoid -> F * z
    """

    def __init__(self, in_channels: int, se_ratio: float = 0.2):
        super().__init__()
        reduced = max(1, int(in_channels * se_ratio))
        self.gap = nn.AdaptiveAvgPool3d(1)
        self.fc1 = nn.Conv3d(in_channels, reduced, kernel_size=1, bias=True)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv3d(reduced, in_channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.gap(x)
        z = self.fc1(z)
        z = self.act(z)
        z = self.fc2(z)
        z = torch.sigmoid(z)
        return x * z


# ===================================================================
#  3D MBConv block (depthwise)
# ===================================================================

class MBConvBlock3D(nn.Module):
    """3D MBConv: expand 1x1 -> DW kxk -> SE -> project 1x1 + skip.

    Mirrors MBConvBlock in the TF reference but with 3D ops and
    SiLU activation (matches the canonical EfficientNetV2 recipe).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        expand_ratio: int,
        kernel_size: int = 3,
        stride: int = 1,
        se_ratio: float = 0.2,
        bn_momentum: float = 0.1,
        bn_epsilon: float = 1e-3,
    ):
        super().__init__()
        self._has_se = (
            se_ratio is not None and 0.0 < se_ratio <= 1.0
        )
        self._stride = stride
        self._can_skip = (
            stride == 1 and in_channels == out_channels
        )

        mid = in_channels * expand_ratio
        k = (kernel_size, kernel_size, kernel_size)
        s = (stride, stride, stride)
        p = (kernel_size // 2,) * 3

        layers: List[nn.Module] = []

        # Expansion 1x1x1
        if expand_ratio != 1:
            layers += [
                nn.Conv3d(in_channels, mid, kernel_size=1,
                          stride=1, padding=0, bias=False),
                nn.BatchNorm3d(mid, momentum=bn_momentum, eps=bn_epsilon),
                nn.SiLU(inplace=True),
            ]

        # Depthwise kxkxk
        layers += [
            nn.Conv3d(mid, mid, kernel_size=k, stride=s, padding=p,
                      groups=mid, bias=False),
            nn.BatchNorm3d(mid, momentum=bn_momentum, eps=bn_epsilon),
            nn.SiLU(inplace=True),
        ]

        # Squeeze-Excitation
        if self._has_se:
            layers.append(SE3D(mid, se_ratio=se_ratio))

        # Project 1x1x1
        layers += [
            nn.Conv3d(mid, out_channels, kernel_size=1,
                      stride=1, padding=0, bias=False),
            nn.BatchNorm3d(out_channels, momentum=bn_momentum, eps=bn_epsilon),
        ]

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self._can_skip:
            out = out + x
        return out


# ===================================================================
#  3D Fused-MBConv block
# ===================================================================

class FusedMBConvBlock3D(nn.Module):
    """3D Fused-MBConv: fuses expand 1x1 + DW kxk into a single kxk conv.

    When expand_ratio == 1 the spatial conv absorbs the down/upsampling
    stride and there is no separate expansion; the trailing activation
    is applied.  When expand_ratio > 1, an expansion kxk (with stride)
    precedes the 1x1 project (with stride 1).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        expand_ratio: int,
        kernel_size: int = 3,
        stride: int = 1,
        se_ratio: float = 0.2,
        bn_momentum: float = 0.1,
        bn_epsilon: float = 1e-3,
    ):
        super().__init__()
        self._has_se = (
            se_ratio is not None and 0.0 < se_ratio <= 1.0
        )
        self._stride = stride
        self._expand_ratio = expand_ratio
        self._can_skip = (
            stride == 1 and in_channels == out_channels
        )

        k = (kernel_size, kernel_size, kernel_size)

        layers: List[nn.Module] = []

        if expand_ratio != 1:
            # Expansion: kxk conv with the block's stride.
            mid = in_channels * expand_ratio
            layers += [
                nn.Conv3d(in_channels, mid, kernel_size=k,
                          stride=(stride, stride, stride),
                          padding=(kernel_size // 2,) * 3, bias=False),
                nn.BatchNorm3d(mid, momentum=bn_momentum, eps=bn_epsilon),
                nn.SiLU(inplace=True),
            ]
            if self._has_se:
                layers.append(SE3D(mid, se_ratio=se_ratio))
            # Project 1x1 stride-1.
            layers += [
                nn.Conv3d(mid, out_channels, kernel_size=1,
                          stride=1, padding=0, bias=False),
                nn.BatchNorm3d(out_channels, momentum=bn_momentum,
                               eps=bn_epsilon),
            ]
        else:
            # expand_ratio == 1: the spatial kxk conv IS the project, and
            # activation is applied after the project.
            layers += [
                nn.Conv3d(in_channels, out_channels, kernel_size=k,
                          stride=(stride, stride, stride),
                          padding=(kernel_size // 2,) * 3, bias=False),
                nn.BatchNorm3d(out_channels, momentum=bn_momentum,
                               eps=bn_epsilon),
                nn.SiLU(inplace=True),
            ]

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self._can_skip:
            out = out + x
        return out


# ===================================================================
#  3D Stem
# ===================================================================

class Stem3D(nn.Module):
    """3D stem: 3x3x3 stride-2 conv + BN + SiLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 24,
        bn_momentum: float = 0.1,
        bn_epsilon: float = 1e-3,
    ):
        super().__init__()
        self.conv = nn.Conv3d(
            in_channels, out_channels,
            kernel_size=3, stride=2, padding=1, bias=False,
        )
        self.bn = nn.BatchNorm3d(out_channels,
                                 momentum=bn_momentum, eps=bn_epsilon)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


# ===================================================================
#  3D Head (1x1x1 conv to feature_size, GAP, flatten)
# ===================================================================

class Head3D(nn.Module):
    """3D head: 1x1x1 conv to feature_size + BN + SiLU + AdaptiveAvgPool3d."""

    def __init__(
        self,
        in_channels: int,
        feature_dim: int = 1280,
        bn_momentum: float = 0.1,
        bn_epsilon: float = 1e-3,
    ):
        super().__init__()
        self.conv = nn.Conv3d(
            in_channels, feature_dim,
            kernel_size=1, stride=1, padding=0, bias=False,
        )
        self.bn = nn.BatchNorm3d(feature_dim,
                                 momentum=bn_momentum, eps=bn_epsilon)
        self.act = nn.SiLU(inplace=True)
        self.gap = nn.AdaptiveAvgPool3d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn(self.conv(x)))
        x = self.gap(x)         # (B, 1280, 1, 1, 1)
        return torch.flatten(x, 1)  # (B, 1280)


# ===================================================================
#  3D EfficientNetV2 Encoder
# ===================================================================

class EffNetV2Encoder3D(nn.Module):
    """3D EfficientNetV2-S encoder.

    Produces a 1280-d embedding for any (B, 4, Z, Y, X) input.
    Variable input size is supported because Head3D uses
    AdaptiveAvgPool3d(1) and the spatial convs use 'same' padding
    with appropriate stride.
    """

    def __init__(
        self,
        in_channels: int = 4,
        block_args: Optional[List[dict]] = None,
        feature_dim: int = EFFICIENTNETV2_S_FEATURE_DIM,
        bn_momentum: float = 0.1,
        bn_epsilon: float = 1e-3,
    ):
        super().__init__()
        if block_args is None:
            block_args = EFFICIENTNETV2_S_BLOCK_ARGS

        # Stem
        stem_out = block_args[0]["input_filters"]
        self.stem = Stem3D(
            in_channels=in_channels,
            out_channels=stem_out,
            bn_momentum=bn_momentum,
            bn_epsilon=bn_epsilon,
        )

        # Body: stack of blocks per stage
        blocks: List[nn.Module] = []
        for stage_idx, ba in enumerate(block_args):
            in_f = ba["input_filters"]
            out_f = ba["output_filters"]
            k = ba["kernel_size"]
            s = ba["strides"]
            e = ba["expand_ratio"]
            se = ba["se_ratio"]
            n = ba["num_repeat"]
            ctype = ba["conv_type"]

            block_cls = (
                FusedMBConvBlock3D if ctype == 1 else MBConvBlock3D
            )
            # First block of each stage carries the stride
            blocks.append(block_cls(
                in_channels=in_f,
                out_channels=out_f,
                expand_ratio=e,
                kernel_size=k,
                stride=s,
                se_ratio=se,
                bn_momentum=bn_momentum,
                bn_epsilon=bn_epsilon,
            ))
            # Remaining blocks have stride=1, same in==out
            for _ in range(n - 1):
                blocks.append(block_cls(
                    in_channels=out_f,
                    out_channels=out_f,
                    expand_ratio=e,
                    kernel_size=k,
                    stride=1,
                    se_ratio=se,
                    bn_momentum=bn_momentum,
                    bn_epsilon=bn_epsilon,
                ))

        self.blocks = nn.Sequential(*blocks)

        # Head: 1x1 to 1280, BN, SiLU, GAP
        last_out = block_args[-1]["output_filters"]
        self.head = Head3D(
            in_channels=last_out,
            feature_dim=feature_dim,
            bn_momentum=bn_momentum,
            bn_epsilon=bn_epsilon,
        )
        self.feature_dim = feature_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        return x


# ===================================================================
#  3D EfficientNetV2 Classifier (encoder + head)
# ===================================================================

class EffNetV2Classifier(nn.Module):
    """3D EfficientNetV2-S encoder + classifier head for binary pCR.

    Parameters
    ----------
    cfg : Config
        Pipeline configuration (channels, dims, dropout, etc.).
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        # ── Encoder ────────────────────────────────────────────────
        self.encoder = EffNetV2Encoder3D(
            in_channels=cfg.n_input_channels,
            block_args=EFFICIENTNETV2_S_BLOCK_ARGS,
            feature_dim=EFFICIENTNETV2_S_FEATURE_DIM,
        )
        self.embedding_dim = self.encoder.feature_dim

        # ── Classifier head ────────────────────────────────────────
        # Scale up hidden_dim proportionally to the larger embedding
        # (1280 vs ResNet18's 512) — same trick as DenseNet121.
        hidden = max(cfg.hidden_dim, 256)
        self.head = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(self.embedding_dim, hidden),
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
        embedding : (B, 1280)
        """
        return self.encoder(x)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Full forward pass: encoder -> embedding -> logit.

        Parameters
        ----------
        x : (B, C, Z, Y, X)

        Returns
        -------
        logit     : (B, 1)        raw logit (apply sigmoid for probability)
        embedding : (B, 1280)     detached embedding for analysis
        """
        emb = self.forward_embedding(x)   # (B, 1280)
        logit = self.head(emb)            # (B, 1)
        return logit, emb.detach()        # detach embedding to save memory


# ===================================================================
#  Factory / loss helpers
# ===================================================================

def build_model(cfg: Config) -> EffNetV2Classifier:
    """Create 3D EfficientNetV2-S model and move it to the configured device."""
    model = EffNetV2Classifier(cfg)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Parameter count
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"  Model: 3D EfficientNetV2-S + head  ({n_params:,} trainable params)"
    )
    print(
        f"  Input:  ({cfg.n_input_channels}, Z, Y, X)  full min-crop at 1mm iso"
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

    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    pos_weight = pos_weight.to(device)

    print(
        f"  Loss: BCEWithLogitsLoss  (pos_weight={n_neg / n_pos:.2f}, "
        f"pCR+={n_pos}, pCR-={n_neg})"
    )
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)


# Compatibility alias so trainer.py's
# `from model import ResNet18Classifier, build_model`
# works unchanged when sys.modules['model'] is patched to this module.
ResNet18Classifier = EffNetV2Classifier
