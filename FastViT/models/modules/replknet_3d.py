#
# 3D port of ReparamLargeKernelConv (Apple ml-fastvit, RepLKNet style).
#
# Original 2D ReparamLargeKernelConv:
#   Parallel 3x3 + kxk branches; reparameterized into a single kxk conv
#   at inference.
#
# This 3D version preserves the structure: kernels, padding, stride,
# groups are accepted as either an int (broadcast to 3-tuple) or a
# 3-tuple of ints.
#

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_3tuple(x):
    if isinstance(x, int):
        return (x, x, x)
    if isinstance(x, (tuple, list)):
        assert len(x) == 3
        return tuple(x)
    raise TypeError(f"Cannot convert {type(x)} to 3-tuple")


class ReparamLargeKernelConv3d(nn.Module):
    """Reparameterizable large-kernel conv (3D, depthwise)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride: int,
        groups: int,
        small_kernel: int = 3,
        inference_mode: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _to_3tuple(kernel_size)
        self.stride = stride
        self.groups = groups
        self.inference_mode = inference_mode
        self.small_kernel = _to_3tuple(small_kernel)

        if inference_mode:
            # Build the equivalent single conv
            self.reparam_conv = nn.Conv3d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=self.kernel_size,
                stride=self.stride,
                padding=tuple(k // 2 for k in self.kernel_size),
                dilation=1,
                groups=groups,
                bias=True,
            )
        else:
            # 3x3x3 conv branch
            self.small_conv = nn.Sequential(
                nn.Conv3d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=self.small_kernel,
                    stride=self.stride,
                    padding=tuple(k // 2 for k in self.small_kernel),
                    dilation=1,
                    groups=groups,
                    bias=False,
                ),
                nn.BatchNorm3d(num_features=out_channels),
            )
            # large-kxk conv branch
            self.large_conv = nn.Sequential(
                nn.Conv3d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=self.kernel_size,
                    stride=self.stride,
                    padding=tuple(k // 2 for k in self.kernel_size),
                    dilation=1,
                    groups=groups,
                    bias=False,
                ),
                nn.BatchNorm3d(num_features=out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "reparam_conv"):
            return self.reparam_conv(x)
        return self.small_conv(x) + self.large_conv(x)

    def reparameterize(self) -> None:
        """Collapse small_conv + large_conv into a single equivalent conv."""
        if self.inference_mode:
            return
        if hasattr(self, "reparam_conv"):
            return

        w_small, b_small = self._fuse_bn(self.small_conv[0], self.small_conv[1])
        w_large, b_large = self._fuse_bn(self.large_conv[0], self.large_conv[1])

        # Pad the small kernel up to the large kernel size
        target_shape = w_large.shape[2:]
        w_small = self._pad_kernel(w_small, target_shape)

        w_final = w_small + w_large
        b_final = b_small + b_large

        self.reparam_conv = nn.Conv3d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=tuple(k // 2 for k in self.kernel_size),
            dilation=1,
            groups=self.groups,
            bias=True,
        )
        self.reparam_conv.weight.data = w_final
        self.reparam_conv.bias.data = b_final

        for p in self.parameters():
            p.detach_()
        self.__delattr__("small_conv")
        self.__delattr__("large_conv")

    @staticmethod
    def _fuse_bn(conv, bn):
        """Fuse Conv3d + BN3d into a single equivalent Conv3d weight+bias."""
        w = conv.weight
        b = conv.bias
        if b is None:
            b = torch.zeros(w.size(0), device=w.device, dtype=w.dtype)
        bn_mean = bn.running_mean
        bn_var = bn.running_var
        bn_gamma = bn.weight
        bn_beta = bn.bias
        bn_eps = bn.eps
        if bn_gamma is None:
            bn_gamma = torch.ones_like(bn_mean)
        if bn_beta is None:
            bn_beta = torch.zeros_like(bn_mean)
        scale = bn_gamma / torch.sqrt(bn_var + bn_eps)
        w_fused = w * scale.view(-1, 1, 1, 1, 1)
        b_fused = (b - bn_mean) * scale + bn_beta
        return w_fused, b_fused

    @staticmethod
    def _pad_kernel(w, target_shape):
        kd, kh, kw = w.shape[2], w.shape[3], w.shape[4]
        td, th, tw = target_shape
        pd0, ph0, pw0 = (td - kd) // 2, (th - kh) // 2, (tw - kw) // 2
        pd1, ph1, pw1 = td - kd - pd0, th - kh - ph0, tw - kw - pw0
        return torch.nn.functional.pad(w, [pw0, pw1, ph0, ph1, pd0, pd1])
