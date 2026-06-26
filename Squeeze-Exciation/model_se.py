"""
3D ResNet18 + Squeeze-and-Excitation (SE) classifier for pCR prediction.

Architecture:
    Custom SE-ResNet18 built from MONAI ResNet18 sub-blocks
      -> ChannelSELayer (monai) after each stage
      -> Global Average Pool -> 512-d embedding
      -> Dropout -> Linear(512->128) -> ReLU -> Dropout -> Linear(128->1)

SE layers use channel-wise recalibration:
    z = GAP(F) -> Linear(r) -> ReLU -> Linear(C/r) -> Sigmoid -> F_scaled

References:
    Hu et al., "Squeeze-and-Excitation Networks", arXiv:1709.01507
"""
import torch
import torch.nn as nn
from typing import Tuple

from monai.networks.blocks import ChannelSELayer

from config import Config


class ResBlock3d(nn.Module):
    """
    3D Residual Block with two conv layers.
    
    Architecture:
        x -> Conv3d -> BN -> ReLU -> Conv3d -> BN -> (+shortcut) -> ReLU
    """
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        
        # First conv block
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # Second conv block
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, 
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)
        
        # Shortcut connection
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, 
                         stride=stride, bias=False),
                nn.BatchNorm3d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += identity
        out = self.relu(out)
        return out


class SEResNet18Encoder(nn.Module):
    """
    SE-ResNet18 encoder: standard ResNet18 components + SE layers after each stage.

    ResNet18 structure:
        conv1  -> layer1 (64ch)  -> SE
      -> layer2 (128ch) -> SE
      -> layer3 (256ch) -> SE
      -> layer4 (512ch) -> SE
      -> GAP
    """

    def __init__(self, n_input_channels: int = 4, se_reduction: int = 2):
        super().__init__()

        # -- Stem -----------------------------------------------------------
        # conv1: 7x7x7, stride=2, padding=3 -> 64 channels, 1/2 spatial
        self.conv1 = nn.Conv3d(
            n_input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        # -- Residual stages ---------------------------------------------------
        # layer1: 2x ResBlock, 64ch, stride=1  (output: 64, 1/4 spatial)
        self.layer1 = nn.Sequential(
            ResBlock3d(64, 64, stride=1),
            ResBlock3d(64, 64, stride=1),
        )
        self.se1 = ChannelSELayer(spatial_dims=3, in_channels=64, r=se_reduction)

        # layer2: 2x ResBlock, 128ch, stride=2  (output: 128, 1/8 spatial)
        self.layer2 = nn.Sequential(
            ResBlock3d(64, 128, stride=2),
            ResBlock3d(128, 128, stride=1),
        )
        self.se2 = ChannelSELayer(spatial_dims=3, in_channels=128, r=se_reduction)

        # layer3: 2x ResBlock, 256ch, stride=2  (output: 256, 1/16 spatial)
        self.layer3 = nn.Sequential(
            ResBlock3d(128, 256, stride=2),
            ResBlock3d(256, 256, stride=1),
        )
        self.se3 = ChannelSELayer(spatial_dims=3, in_channels=256, r=se_reduction)

        # layer4: 2x ResBlock, 512ch, stride=2  (output: 512, 1/32 spatial)
        self.layer4 = nn.Sequential(
            ResBlock3d(256, 512, stride=2),
            ResBlock3d(512, 512, stride=1),
        )
        self.se4 = ChannelSELayer(spatial_dims=3, in_channels=512, r=se_reduction)

        # -- Global Average Pool ----------------------------------------------
        self.global_avgpool = nn.AdaptiveAvgPool3d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # Stage 1 + SE
        x = self.layer1(x)
        x = self.se1(x)

        # Stage 2 + SE
        x = self.layer2(x)
        x = self.se2(x)

        # Stage 3 + SE
        x = self.layer3(x)
        x = self.se3(x)

        # Stage 4 + SE
        x = self.layer4(x)
        x = self.se4(x)

        # GAP
        x = self.global_avgpool(x)
        x = x.view(x.size(0), -1)
        return x


class SEResNet18Classifier(nn.Module):
    """
    SE-ResNet18 encoder + classifier head for binary pCR prediction.

    Parameters
    ----------
    cfg : Config
        Pipeline configuration (channels, dims, dropout, etc.).
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        # -- SE-ResNet18 Encoder -----------------------------------------
        self.encoder = SEResNet18Encoder(
            n_input_channels=cfg.n_input_channels,
            se_reduction=2,  # reduction ratio r=2
        )
        self.embedding_dim = 512

        # -- Classifier head ------------------------------------------------
        self.head = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(512, cfg.hidden_dim),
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
        embedding : (B, 512)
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
        logit     : (B, 1)  - raw logit (apply sigmoid for probability)
        embedding : (B, 512) - detached embedding for analysis
        """
        emb = self.forward_embedding(x)  # (B, 512)
        logit = self.head(emb)          # (B, 1)
        return logit, emb.detach()       # detach embedding to save memory


def build_model(cfg: Config) -> SEResNet18Classifier:
    """Create SE-ResNet18 model and move to device."""
    model = SEResNet18Classifier(cfg)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Parameter count
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model: 3D SE-ResNet18 + head  ({n_params:,} trainable params)")
    print(f"  Input:  ({cfg.n_input_channels}, Z, Y, X)  full min-crop at 1mm iso")
    print(f"  Embedding: {model.embedding_dim}-d")
    print(f"  SE layers: ChannelSELayer(r=2) after each of 4 ResNet stages")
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


# Compatibility alias so trainer_v2.py's `from model import ResNet18Classifier`
# works unchanged when sys.modules['model'] is patched to this module.
ResNet18Classifier = SEResNet18Classifier
