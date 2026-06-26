"""
3D MobileOne block used by FastViT.

Faithful 3D adaptation of Apple ml-fastvit MobileOne behavior:
  - rbr_skip (identity BN branch when in==out and stride==1)
  - rbr_scale (1x1x1 Conv+BN branch when kernel_size>1 and enabled)
  - rbr_conv  (N Conv+BN branches)
  - branch fusion into one Conv3d for inference
"""

from typing import Union, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_3tuple(x: Union[int, Tuple[int, int, int]]) -> Tuple[int, int, int]:
    if isinstance(x, int):
        return (x, x, x)
    if isinstance(x, (tuple, list)):
        assert len(x) == 3
        return tuple(x)
    raise TypeError(f"Cannot convert {type(x)} to 3-tuple")


class SE3d(nn.Module):
    def __init__(self, channels: int, rd_ratio: float = 0.0625) -> None:
        super().__init__()
        hidden = max(1, int(channels * rd_ratio))
        self.gap = nn.AdaptiveAvgPool3d(1)
        self.fc1 = nn.Conv3d(channels, hidden, kernel_size=1, bias=True)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv3d(hidden, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.gap(x)
        z = self.fc1(z)
        z = self.act(z)
        z = self.fc2(z)
        return x * torch.sigmoid(z)


class MobileOneBlock3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        inference_mode: bool = False,
        use_se: bool = False,
        use_act: bool = True,
        use_scale_branch: bool = True,
        num_conv_branches: int = 1,
    ) -> None:
        super().__init__()
        self.inference_mode = inference_mode
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.groups = groups
        self.stride = stride
        self.padding = _to_3tuple(padding)
        self.dilation = _to_3tuple(dilation)
        self.kernel_size = _to_3tuple(kernel_size)
        self.num_conv_branches = num_conv_branches

        self.se = SE3d(out_channels) if use_se else nn.Identity()
        self.activation = nn.GELU() if use_act else nn.Identity()

        if inference_mode:
            self.reparam_conv = nn.Conv3d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=self.kernel_size,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
                groups=groups,
                bias=True,
            )
            return

        # Skip branch (identity BN), like Apple MobileOne rbr_skip.
        self.rbr_skip = (
            nn.BatchNorm3d(num_features=in_channels)
            if (out_channels == in_channels and stride == 1)
            else None
        )

        # Scale branch (1x1x1 Conv+BN)
        self.rbr_scale = None
        if self.kernel_size != (1, 1, 1) and use_scale_branch:
            self.rbr_scale = nn.Sequential(
                nn.Conv3d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=1,
                    stride=self.stride,
                    padding=0,
                    dilation=self.dilation,
                    groups=self.groups,
                    bias=False,
                ),
                nn.BatchNorm3d(num_features=out_channels),
            )

        # Main conv branches
        self.rbr_conv = None
        if num_conv_branches > 0:
            self.rbr_conv = nn.ModuleList()
            for _ in range(num_conv_branches):
                self.rbr_conv.append(
                    nn.Sequential(
                        nn.Conv3d(
                            in_channels=in_channels,
                            out_channels=out_channels,
                            kernel_size=self.kernel_size,
                            stride=self.stride,
                            padding=self.padding,
                            dilation=self.dilation,
                            groups=self.groups,
                            bias=False,
                        ),
                        nn.BatchNorm3d(num_features=out_channels),
                    )
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.inference_mode:
            out = self.reparam_conv(x)
            out = self.se(out)
            out = self.activation(out)
            return out

        identity_out = self.rbr_skip(x) if self.rbr_skip is not None else 0
        scale_out = self.rbr_scale(x) if self.rbr_scale is not None else 0
        out = identity_out + scale_out

        if self.rbr_conv is not None:
            for branch in self.rbr_conv:
                out = out + branch(x)

        out = self.se(out)
        out = self.activation(out)
        return out

    def reparameterize(self) -> None:
        if self.inference_mode:
            return

        kernel, bias = self._get_kernel_bias()
        self.reparam_conv = nn.Conv3d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            bias=True,
        )
        self.reparam_conv.weight.data = kernel
        self.reparam_conv.bias.data = bias

        for p in self.parameters():
            p.detach_()

        self.__delattr__("rbr_skip")
        self.__delattr__("rbr_scale")
        self.__delattr__("rbr_conv")
        self.inference_mode = True

    def _get_kernel_bias(self):
        # Conv branches
        kernel_conv = 0
        bias_conv = 0
        if self.rbr_conv is not None:
            for branch in self.rbr_conv:
                k, b = self._fuse_bn_tensor(branch)
                kernel_conv = kernel_conv + k
                bias_conv = bias_conv + b

        # Scale branch
        kernel_scale = 0
        bias_scale = 0
        if self.rbr_scale is not None:
            kernel_scale, bias_scale = self._fuse_bn_tensor(self.rbr_scale)
            kernel_scale = self._pad_kernel(kernel_scale)

        # Skip branch
        kernel_identity = 0
        bias_identity = 0
        if self.rbr_skip is not None:
            kernel_identity, bias_identity = self._fuse_bn_tensor(self.rbr_skip)

        kernel_final = kernel_conv + kernel_scale + kernel_identity
        bias_final = bias_conv + bias_scale + bias_identity
        return kernel_final, bias_final

    def _fuse_bn_tensor(self, branch):
        if branch is None:
            return 0, 0

        if isinstance(branch, nn.Sequential):
            conv = branch[0]
            bn = branch[1]
            kernel = conv.weight
            running_mean = bn.running_mean
            running_var = bn.running_var
            gamma = bn.weight
            beta = bn.bias
            eps = bn.eps
        else:
            # Identity BN branch
            assert isinstance(branch, nn.BatchNorm3d)
            if not hasattr(self, "id_tensor"):
                input_dim = self.in_channels // self.groups
                kernel_value = torch.zeros(
                    (
                        self.in_channels,
                        input_dim,
                        self.kernel_size[0],
                        self.kernel_size[1],
                        self.kernel_size[2],
                    ),
                    dtype=branch.weight.dtype,
                    device=branch.weight.device,
                )
                for i in range(self.in_channels):
                    kernel_value[
                        i,
                        i % input_dim,
                        self.kernel_size[0] // 2,
                        self.kernel_size[1] // 2,
                        self.kernel_size[2] // 2,
                    ] = 1
                self.id_tensor = kernel_value
            kernel = self.id_tensor
            running_mean = branch.running_mean
            running_var = branch.running_var
            gamma = branch.weight
            beta = branch.bias
            eps = branch.eps

        std = torch.sqrt(running_var + eps)
        t = (gamma / std).reshape(-1, 1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std

    def _pad_kernel(self, kernel: torch.Tensor) -> torch.Tensor:
        if isinstance(kernel, (int, float)) and kernel == 0:
            return 0
        if kernel.shape[2:] == self.kernel_size:
            return kernel

        kd, kh, kw = kernel.shape[2:]
        td, th, tw = self.kernel_size
        pd0, ph0, pw0 = (td - kd) // 2, (th - kh) // 2, (tw - kw) // 2
        pd1, ph1, pw1 = td - kd - pd0, th - kh - ph0, tw - kw - pw0
        return F.pad(kernel, [pw0, pw1, ph0, ph1, pd0, pd1])
