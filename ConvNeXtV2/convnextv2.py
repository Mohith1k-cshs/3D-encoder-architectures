# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modified for 3D volumetric inputs: [B, C, D, H, W]

from typing import Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import trunc_normal_, DropPath


Size3 = Union[int, Tuple[int, int, int]]


def _to_3tuple(x: Size3) -> Tuple[int, int, int]:
    if isinstance(x, int):
        return (x, x, x)
    if len(x) != 3:
        raise ValueError(f"Expected int or 3-tuple, got {x}")
    return tuple(int(v) for v in x)


class LayerNorm3d(nn.Module):
    """
    LayerNorm for 3D tensors.

    Supports:
      channels_last:  [B, D, H, W, C]
      channels_first: [B, C, D, H, W]
    """

    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        if data_format not in ("channels_last", "channels_first"):
            raise ValueError(f"Unsupported data_format: {data_format}")

        self.normalized_shape = (normalized_shape,)
        self.eps = eps
        self.data_format = data_format
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(
                x,
                self.normalized_shape,
                self.weight,
                self.bias,
                self.eps,
            )

        # channels_first: [B, C, D, H, W]
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return self.weight[:, None, None, None] * x + self.bias[:, None, None, None]


class GRN3d(nn.Module):
    """
    Global Response Normalization for 3D channels-last tensors:
      input shape [B, D, H, W, C]
    """

    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, 1, dim))

    def forward(self, x):
        gx = torch.norm(x, p=2, dim=(1, 2, 3), keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * nx) + self.beta + x


class Block(nn.Module):
    """
    3D ConvNeXtV2 block.

    Input/output:
      [B, C, D, H, W]
    """

    def __init__(self, dim, drop_path=0.0, kernel_size: Size3 = 7):
        super().__init__()
        kernel_size = _to_3tuple(kernel_size)
        padding = tuple(k // 2 for k in kernel_size)

        self.dwconv = nn.Conv3d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=padding,
            groups=dim,
        )
        self.norm = LayerNorm3d(dim, eps=1e-6, data_format="channels_last")
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.grn = GRN3d(4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x):
        residual = x

        # cuDNN depthwise Conv3d kernels have been unstable for this model on
        # mixed HPC GPUs (L40S/H100/H200) with the shared torch build, causing
        # intermittent illegal-memory-access failures exactly at this layer.
        # Force the depthwise op through the non-cuDNN path on CUDA.
        if x.is_cuda:
            with torch.backends.cudnn.flags(enabled=False):
                x = F.conv3d(
                    x,
                    self.dwconv.weight,
                    self.dwconv.bias,
                    stride=self.dwconv.stride,
                    padding=self.dwconv.padding,
                    dilation=self.dwconv.dilation,
                    groups=self.dwconv.groups,
                )
        else:
            x = self.dwconv(x)
        x = x.permute(0, 2, 3, 4, 1)  # [B, C, D, H, W] -> [B, D, H, W, C]
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        x = x.permute(0, 4, 1, 2, 3)  # [B, D, H, W, C] -> [B, C, D, H, W]

        return residual + self.drop_path(x)


class ConvNeXtV2(nn.Module):
    """
    3D ConvNeXtV2 classifier.

    Expected input:
      [B, C, D, H, W]

    Args:
        in_chans: input channels, e.g. 1 for single-volume MRI/CT,
                  >1 for multi-parametric MRI/DCE phases.
        num_classes: classifier output dimension.
        depths: number of blocks per stage.
        dims: channel width per stage.
        drop_path_rate: stochastic depth rate.
        head_init_scale: classifier init scale.
        stem_kernel_size: 3D stem kernel. Default is anisotropic for medical volumes.
        stem_stride: 3D stem stride. Default avoids overly aggressive depth collapse.
        downsample_kernel_size: 3D downsample kernel.
        downsample_stride: 3D downsample stride.
        block_kernel_size: depthwise 3D ConvNeXt kernel.
    """

    def __init__(
        self,
        in_chans=1,
        num_classes=1000,
        depths=(3, 3, 9, 3),
        dims=(96, 192, 384, 768),
        drop_path_rate=0.0,
        head_init_scale=1.0,
        stem_kernel_size: Size3 = (2, 4, 4),
        stem_stride: Size3 = (2, 4, 4),
        downsample_kernel_size: Size3 = (2, 2, 2),
        downsample_stride: Size3 = (2, 2, 2),
        block_kernel_size: Size3 = 7,
    ):
        super().__init__()

        if len(depths) != 4 or len(dims) != 4:
            raise ValueError("ConvNeXtV2 expects 4 stages: len(depths)==4 and len(dims)==4")

        self.depths = tuple(depths)
        self.dims = tuple(dims)

        stem_kernel_size = _to_3tuple(stem_kernel_size)
        stem_stride = _to_3tuple(stem_stride)
        downsample_kernel_size = _to_3tuple(downsample_kernel_size)
        downsample_stride = _to_3tuple(downsample_stride)

        self.downsample_layers = nn.ModuleList()

        stem = nn.Sequential(
            nn.Conv3d(
                in_chans,
                dims[0],
                kernel_size=stem_kernel_size,
                stride=stem_stride,
            ),
            LayerNorm3d(dims[0], eps=1e-6, data_format="channels_first"),
        )
        self.downsample_layers.append(stem)

        for i in range(3):
            downsample_layer = nn.Sequential(
                LayerNorm3d(dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv3d(
                    dims[i],
                    dims[i + 1],
                    kernel_size=downsample_kernel_size,
                    stride=downsample_stride,
                ),
            )
            self.downsample_layers.append(downsample_layer)

        dp_rates = [
            x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))
        ]

        self.stages = nn.ModuleList()
        cur = 0
        for i in range(4):
            stage = nn.Sequential(
                *[
                    Block(
                        dim=dims[i],
                        drop_path=dp_rates[cur + j],
                        kernel_size=block_kernel_size,
                    )
                    for j in range(depths[i])
                ]
            )
            self.stages.append(stage)
            cur += depths[i]

        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)
        self.head = nn.Linear(dims[-1], num_classes)

        self.apply(self._init_weights)
        self.head.weight.data.mul_(head_init_scale)
        self.head.bias.data.mul_(head_init_scale)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv3d, nn.Linear)):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward_features(self, x):
        if x.ndim != 5:
            raise ValueError(
                f"Expected 5D input [B, C, D, H, W], got shape {tuple(x.shape)}"
            )

        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)

        # Global average pooling over D, H, W.
        x = x.mean(dim=(2, 3, 4))
        return self.norm(x)

    def forward(self, x):
        x = self.forward_features(x)
        return self.head(x)


def convnextv2_atto(**kwargs):
    return ConvNeXtV2(depths=(2, 2, 6, 2), dims=(40, 80, 160, 320), **kwargs)


def convnextv2_femto(**kwargs):
    return ConvNeXtV2(depths=(2, 2, 6, 2), dims=(48, 96, 192, 384), **kwargs)


def convnextv2_pico(**kwargs):
    return ConvNeXtV2(depths=(2, 2, 6, 2), dims=(64, 128, 256, 512), **kwargs)


# Backward-compatible alias for the typo in the uploaded file.
def convnext_pico(**kwargs):
    return convnextv2_pico(**kwargs)


def convnextv2_nano(**kwargs):
    return ConvNeXtV2(depths=(2, 2, 8, 2), dims=(80, 160, 320, 640), **kwargs)


def convnextv2_tiny(**kwargs):
    return ConvNeXtV2(depths=(3, 3, 9, 3), dims=(96, 192, 384, 768), **kwargs)


def convnextv2_base(**kwargs):
    return ConvNeXtV2(depths=(3, 3, 27, 3), dims=(128, 256, 512, 1024), **kwargs)


def convnextv2_large(**kwargs):
    return ConvNeXtV2(depths=(3, 3, 27, 3), dims=(192, 384, 768, 1536), **kwargs)


def convnextv2_huge(**kwargs):
    return ConvNeXtV2(depths=(3, 3, 27, 3), dims=(352, 704, 1408, 2816), **kwargs)