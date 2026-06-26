"""SimMIM-style masked image modeling for 3D MONAI Swin encoder.

This module is intentionally minimal and architecture-aligned with the
existing Swin-Transformer code in this repository:
  - Input is 4-channel (Ch0-2 MRI, Ch3 binary mask)
  - Random token masking at patch-embed resolution
  - Learnable mask token replacement before Swin stages
  - Lightweight reconstruction head
  - Masked L1 reconstruction objective

No external pretrained weights are required.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from monai.networks.nets.swin_unetr import SwinTransformer


def random_mask_3d(
    batch_size: int,
    spatial_shape: Sequence[int],
    mask_ratio: float,
    device: torch.device,
) -> torch.Tensor:
    """Generate random binary masks at patch-token resolution.

    Returns:
        mask: (B, Dp, Hp, Wp), values {0,1}
    """
    dp, hp, wp = int(spatial_shape[0]), int(spatial_shape[1]), int(spatial_shape[2])
    token_count = dp * hp * wp
    n_mask = max(1, int(math.ceil(token_count * float(mask_ratio))))

    mask = torch.zeros((batch_size, token_count), dtype=torch.float32, device=device)
    for b in range(batch_size):
        idx = torch.randperm(token_count, device=device)[:n_mask]
        mask[b, idx] = 1.0
    return mask.view(batch_size, dp, hp, wp)


class SimMIM3D(nn.Module):
    """3D SimMIM wrapper around MONAI SwinTransformer."""

    def __init__(
        self,
        in_channels: int = 4,
        embed_dim: int = 48,
        patch_size: Union[int, Sequence[int]] = 2,
        depths: Sequence[int] = (2, 2, 2, 2),
        num_heads: Sequence[int] = (3, 6, 12, 24),
        window_size: Sequence[int] = (7, 7, 7),
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.1,
        attn_drop_rate: float = 0.1,
        drop_path_rate: float = 0.2,
        use_checkpoint: bool = True,
        mask_ratio: float = 0.6,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.mask_ratio = float(mask_ratio)

        patch_sizes = (patch_size,) * 3 if isinstance(patch_size, int) else tuple(patch_size)
        self.patch_size = patch_sizes

        self.encoder = SwinTransformer(
            in_chans=in_channels,
            embed_dim=embed_dim,
            window_size=tuple(window_size),
            patch_size=patch_sizes,
            depths=tuple(depths),
            num_heads=tuple(num_heads),
            mlp_ratio=mlp_ratio,
            qkv_bias=True,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            use_checkpoint=use_checkpoint,
            spatial_dims=3,
        )

        # Learned token injected at masked patch locations in patch-embed space.
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim, 1, 1, 1))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        # Lightweight reconstruction head from deepest encoder stage.
        bottleneck_dim = int(embed_dim * (2 ** len(depths)))
        self.decoder = nn.Conv3d(bottleneck_dim, in_channels, kernel_size=1, bias=True)

    def _forward_encoder_masked(self, x: torch.Tensor, mask: Optional[torch.Tensor]):
        """Forward through encoder with SimMIM mask-token replacement."""
        x0 = self.encoder.patch_embed(x)  # (B, C0, Dp, Hp, Wp)

        if mask is None:
            mask = random_mask_3d(
                batch_size=int(x0.shape[0]),
                spatial_shape=(int(x0.shape[2]), int(x0.shape[3]), int(x0.shape[4])),
                mask_ratio=self.mask_ratio,
                device=x0.device,
            )
        else:
            if mask.ndim != 4:
                raise ValueError(f"Expected mask shape (B,Dp,Hp,Wp), got {tuple(mask.shape)}")
            expected = (int(x0.shape[0]), int(x0.shape[2]), int(x0.shape[3]), int(x0.shape[4]))
            if tuple(mask.shape) != expected:
                raise ValueError(f"Mask shape {tuple(mask.shape)} does not match patch grid {expected}")

        m = mask.unsqueeze(1).to(dtype=x0.dtype)  # (B,1,Dp,Hp,Wp)
        x0 = x0 * (1.0 - m) + self.mask_token.to(dtype=x0.dtype) * m

        x0 = self.encoder.pos_drop(x0)
        x0_out = self.encoder.proj_out(x0, normalize=True)

        if self.encoder.use_v2:
            x0 = self.encoder.layers1c[0](x0.contiguous())
        x1 = self.encoder.layers1[0](x0.contiguous())
        x1_out = self.encoder.proj_out(x1, normalize=True)

        if self.encoder.use_v2:
            x1 = self.encoder.layers2c[0](x1.contiguous())
        x2 = self.encoder.layers2[0](x1.contiguous())
        x2_out = self.encoder.proj_out(x2, normalize=True)

        if self.encoder.use_v2:
            x2 = self.encoder.layers3c[0](x2.contiguous())
        x3 = self.encoder.layers3[0](x2.contiguous())
        x3_out = self.encoder.proj_out(x3, normalize=True)

        if self.encoder.use_v2:
            x3 = self.encoder.layers4c[0](x3.contiguous())
        x4 = self.encoder.layers4[0](x3.contiguous())
        x4_out = self.encoder.proj_out(x4, normalize=True)

        _ = (x0_out, x1_out, x2_out, x3_out)  # explicit stage alignment for readability
        return x4_out, mask

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """Return masked-reconstruction loss, reconstructed volume, and patch mask."""
        z, patch_mask = self._forward_encoder_masked(x, mask)  # z: deepest stage feature map

        x_rec_low = self.decoder(z)
        x_rec = F.interpolate(x_rec_low, size=x.shape[2:], mode="trilinear", align_corners=False)

        voxel_mask = F.interpolate(
            patch_mask.unsqueeze(1).float(),
            size=x.shape[2:],
            mode="nearest",
        )
        loss_recon = F.l1_loss(x_rec, x, reduction="none")
        denom = voxel_mask.sum().clamp_min(1.0) * float(self.in_channels)
        loss = (loss_recon * voxel_mask).sum() / denom

        return loss, x_rec, patch_mask

    def encoder_state_dict(self):
        return self.encoder.state_dict()
