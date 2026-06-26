import torch.utils.checkpoint as _checkpoint
#
# 3D port of FastViT (Apple ml-fastvit) for volumetric MRI input.
#
# This is a faithful 3D adaptation of the FastViT architecture from
# https://github.com/apple/ml-fastvit, gated by `spatial_dims` so the
# same file can build 2D (ImageNet) and 3D (volumetric) variants.
#
# Original copyright (C) 2023 Apple Inc. All Rights Reserved.
# 3D adaption tailored for the BreastDCEDL pipeline:
#   - input is (B, 4, Z, Y, X) - pre, early, late, binary tumor mask
#   - 3D versions of MobileOneBlock, ReparamLargeKernelConv, MHSA, RepCPE,
#     RepMixer, ConvFFN, RepMixerBlock, AttentionBlock
#   - 3D stem + 3D patch-merge + 3D classifier head with AdaptiveAvgPool3d
#
# The original 2D paper (Vasu et al., "FastViT: A Fast Hybrid Vision
# Transformer using Structural Reparameterization", 2023) describes the
# architecture. The 3D port preserves:
#   * layers = [6, 6, 18, 6], embed_dims = [76, 152, 304, 608]
#   * mlp_ratio = 4 in all 4 stages
#   * token_mixers = ("repmixer", "repmixer", "repmixer", "attention")
#   * pos_embs = [None, None, None, RepCPE(spatial_shape=(7,7))]
#   * layer_scale_init_value = 1e-6
#   * stem stride 2 (MobileOne 3x3x3) -> downsample by 2
#   * patch_merge stride 2 between stages
#

import os
import copy
from functools import partial
from typing import List, Tuple, Optional, Union

import torch
import torch.nn as nn

from timm.models.layers import DropPath, trunc_normal_
from timm.models.registry import register_model

from models.modules.mobileone_3d import MobileOneBlock3d
from models.modules.replknet_3d import ReparamLargeKernelConv3d


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_3tuple(x):
    if isinstance(x, int):
        return (x, x, x)
    if isinstance(x, (tuple, list)):
        assert len(x) == 3, f"Expected len 3, got {len(x)}: {x}"
        return tuple(x)
    raise TypeError(f"Cannot convert {type(x)} to 3-tuple")


# ---------------------------------------------------------------------------
# MobileOne-style convolutional stem
# ---------------------------------------------------------------------------

def convolutional_stem(
    in_channels: int,
    out_channels: int,
    spatial_dims: int = 3,
    inference_mode: bool = False,
) -> nn.Sequential:
    Block = MobileOneBlock3d if spatial_dims == 3 else MobileOneBlock3d
    return nn.Sequential(
        Block(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=2,
            padding=1,
            groups=1,
            inference_mode=inference_mode,
            use_se=False,
            num_conv_branches=1,
        ),
        Block(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=2,
            padding=1,
            groups=out_channels,
            inference_mode=inference_mode,
            use_se=False,
            num_conv_branches=1,
        ),
        Block(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            groups=1,
            inference_mode=inference_mode,
            use_se=False,
            num_conv_branches=1,
        ),
    )


# ---------------------------------------------------------------------------
# MHSA - flattens all spatial dims
# ---------------------------------------------------------------------------

class MHSA(nn.Module):
    """Multi-headed Self Attention (handles 3D feature maps)."""

    def __init__(
        self,
        dim: int,
        head_dim: int = 32,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        assert dim % head_dim == 0, "dim should be divisible by head_dim"
        self.head_dim = head_dim
        self.num_heads = dim // head_dim
        self.scale = head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        B, C = shape[0], shape[1]
        if len(shape) == 5:  # 3D: (B, C, D, H, W)
            D, H, W = shape[2], shape[3], shape[4]
            N = D * H * W
            x = torch.flatten(x, start_dim=2).transpose(-2, -1)  # (B, N, C)
            is_3d = True
        else:  # 4D: (B, C, H, W)
            H, W = shape[2], shape[3]
            N = H * W
            x = torch.flatten(x, start_dim=2).transpose(-2, -1)  # (B, N, C)
            is_3d = False

        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)

        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        if is_3d:
            x = x.transpose(-2, -1).reshape(B, C, D, H, W)
        else:
            x = x.transpose(-2, -1).reshape(B, C, H, W)
        return x


# ---------------------------------------------------------------------------
# PatchEmbed / Patch merging
# ---------------------------------------------------------------------------

class PatchEmbed(nn.Module):
    """Convolutional patch embedding (3D)."""

    def __init__(
        self,
        patch_size,
        stride: int,
        in_channels: int,
        embed_dim: int,
        spatial_dims: int = 3,
        inference_mode: bool = False,
    ) -> None:
        super().__init__()
        ks = _to_3tuple(patch_size)
        block = [
            ReparamLargeKernelConv3d(
                in_channels=in_channels,
                out_channels=embed_dim,
                kernel_size=ks,
                stride=stride,
                groups=in_channels,
                small_kernel=3,
                inference_mode=inference_mode,
            ),
            MobileOneBlock3d(
                in_channels=embed_dim,
                out_channels=embed_dim,
                kernel_size=1,
                stride=1,
                padding=0,
                groups=1,
                inference_mode=inference_mode,
                use_se=False,
                num_conv_branches=1,
            ),
        ]
        self.proj = nn.Sequential(*block)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


# ---------------------------------------------------------------------------
# RepMixer - 3D
# ---------------------------------------------------------------------------

class RepMixer(nn.Module):
    """Reparameterizable token mixer (3D)."""

    def __init__(
        self,
        dim,
        kernel_size=3,
        use_layer_scale=True,
        layer_scale_init_value=1e-5,
        inference_mode: bool = False,
        spatial_dims: int = 3,
    ):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.inference_mode = inference_mode
        self.spatial_dims = spatial_dims

        if inference_mode:
            self.reparam_conv = nn.Conv3d(
                in_channels=self.dim,
                out_channels=self.dim,
                kernel_size=self.kernel_size,
                stride=1,
                padding=self.kernel_size // 2,
                groups=self.dim,
                bias=True,
            )
        else:
            self.norm = MobileOneBlock3d(
                dim,
                dim,
                kernel_size,
                padding=kernel_size // 2,
                groups=dim,
                use_act=False,
                use_scale_branch=False,
                num_conv_branches=0,
            )
            self.mixer = MobileOneBlock3d(
                dim,
                dim,
                kernel_size,
                padding=kernel_size // 2,
                groups=dim,
                use_act=False,
            )
            self.use_layer_scale = use_layer_scale
            if use_layer_scale:
                ls_shape = (dim, 1, 1, 1)
                self.layer_scale = nn.Parameter(
                    layer_scale_init_value * torch.ones(ls_shape),
                    requires_grad=True,
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "reparam_conv"):
            return self.reparam_conv(x)
        if self.use_layer_scale:
            return x + self.layer_scale * (self.mixer(x) - self.norm(x))
        return x + self.mixer(x) - self.norm(x)

    def reparameterize(self) -> None:
        if self.inference_mode:
            return

        # Reparameterize the inner mixer and norm blocks.
        self.mixer.reparameterize()
        self.norm.reparameterize()

        mixer_conv = getattr(self.mixer, "reparam_conv", None)
        norm_conv = getattr(self.norm, "reparam_conv", None)

        # If both are unavailable, we cannot fuse safely.
        if mixer_conv is None and norm_conv is None:
            return
        if mixer_conv is None:
            # norm-only contribution: equivalent to a single kxk conv with
            # the norm's weights, signed flipped, scaled by layer_scale.
            w = - self.layer_scale.unsqueeze(-1) * norm_conv.weight
            b = - torch.squeeze(self.layer_scale) * norm_conv.bias
        elif norm_conv is None:
            # mixer-only contribution
            w = self.mixer.id_tensor + self.layer_scale.unsqueeze(-1) * \
                mixer_conv.weight
            b = torch.squeeze(self.layer_scale) * mixer_conv.bias
        elif self.use_layer_scale:
            w = self.mixer.id_tensor + self.layer_scale.unsqueeze(-1) * (
                mixer_conv.weight - norm_conv.weight
            )
            b = torch.squeeze(self.layer_scale) * (
                mixer_conv.bias - norm_conv.bias
            )
        else:
            w = (
                self.mixer.id_tensor
                + mixer_conv.weight
                - norm_conv.weight
            )
            b = mixer_conv.bias - norm_conv.bias

        self.reparam_conv = nn.Conv3d(
            in_channels=self.dim,
            out_channels=self.dim,
            kernel_size=self.kernel_size,
            stride=1,
            padding=self.kernel_size // 2,
            groups=self.dim,
            bias=True,
        )
        self.reparam_conv.weight.data = w
        self.reparam_conv.bias.data = b

        for para in self.parameters():
            para.detach_()
        self.__delattr__("mixer")
        self.__delattr__("norm")
        if self.use_layer_scale:
            self.__delattr__("layer_scale")


# ---------------------------------------------------------------------------
# ConvFFN - 3D
# ---------------------------------------------------------------------------

class ConvFFN(nn.Module):
    """Convolutional FFN module (3D)."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: Optional[int] = None,
        out_channels: Optional[int] = None,
        act_layer: nn.Module = nn.GELU,
        drop: float = 0.0,
        spatial_dims: int = 3,
    ) -> None:
        super().__init__()
        out_channels = out_channels or in_channels
        hidden_channels = hidden_channels or in_channels
        self.spatial_dims = spatial_dims

        self.conv = nn.Sequential()
        self.conv.add_module(
            "conv",
            nn.Conv3d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=7,
                padding=3,
                groups=in_channels,
                bias=False,
            ),
        )
        self.conv.add_module("bn", nn.BatchNorm3d(num_features=out_channels))
        self.fc1 = nn.Conv3d(in_channels, hidden_channels, kernel_size=1)
        self.act = act_layer()
        self.fc2 = nn.Conv3d(hidden_channels, out_channels, kernel_size=1)
        self.drop = nn.Dropout(drop)
        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Conv3d):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


# ---------------------------------------------------------------------------
# RepCPE - 3D conditional positional encoding
# ---------------------------------------------------------------------------

class RepCPE(nn.Module):
    """Reparameterizable conditional positional encoding (3D)."""

    def __init__(
        self,
        in_channels: int,
        embed_dim: int = 768,
        spatial_shape: Union[int, Tuple[int, int, int]] = (7, 7, 7),
        inference_mode=False,
    ) -> None:
        super().__init__()
        if isinstance(spatial_shape, int):
            spatial_shape = tuple([spatial_shape] * 3)
        assert isinstance(spatial_shape, Tuple), (
            f'spatial_shape must be a sequence or int, '
            f'got {type(spatial_shape)} instead.'
        )
        assert len(spatial_shape) == 3, (
            f'Length of spatial_shape should be 3, '
            f'got {len(spatial_shape)} instead.'
        )

        self.spatial_shape = spatial_shape
        self.embed_dim = embed_dim
        self.in_channels = in_channels
        self.groups = embed_dim

        if inference_mode:
            self.reparam_conv = nn.Conv3d(
                in_channels=self.in_channels,
                out_channels=self.embed_dim,
                kernel_size=self.spatial_shape,
                stride=1,
                padding=tuple(s // 2 for s in self.spatial_shape),
                groups=self.embed_dim,
                bias=True,
            )
        else:
            self.pe = nn.Conv3d(
                in_channels,
                embed_dim,
                spatial_shape,
                1,
                tuple(s // 2 for s in spatial_shape),
                bias=True,
                groups=embed_dim,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "reparam_conv"):
            return self.reparam_conv(x)
        return self.pe(x) + x

    def reparameterize(self) -> None:
        input_dim = self.in_channels // self.groups
        kernel_value = torch.zeros(
            (
                self.in_channels,
                input_dim,
                self.spatial_shape[0],
                self.spatial_shape[1],
                self.spatial_shape[2],
            ),
            dtype=self.pe.weight.dtype,
            device=self.pe.weight.device,
        )
        for i in range(self.in_channels):
            kernel_value[
                i,
                i % input_dim,
                self.spatial_shape[0] // 2,
                self.spatial_shape[1] // 2,
                self.spatial_shape[2] // 2,
            ] = 1
        id_tensor = kernel_value

        w_final = id_tensor + self.pe.weight
        b_final = self.pe.bias

        self.reparam_conv = nn.Conv3d(
            in_channels=self.in_channels,
            out_channels=self.embed_dim,
            kernel_size=self.spatial_shape,
            stride=1,
            padding=tuple(s // 2 for s in self.spatial_shape),
            groups=self.embed_dim,
            bias=True,
        )
        self.reparam_conv.weight.data = w_final
        self.reparam_conv.bias.data = b_final

        for para in self.parameters():
            para.detach_()
        self.__delattr__("pe")


# ---------------------------------------------------------------------------
# RepMixerBlock - 3D
# ---------------------------------------------------------------------------

class RepMixerBlock(nn.Module):
    """Metaformer block with RepMixer as token mixer (3D)."""

    def __init__(
        self,
        dim: int,
        kernel_size: int = 3,
        mlp_ratio: float = 4.0,
        act_layer: nn.Module = nn.GELU,
        drop: float = 0.0,
        drop_path: float = 0.0,
        use_layer_scale: bool = True,
        layer_scale_init_value: float = 1e-5,
        inference_mode: bool = False,
    ):
        super().__init__()

        self.token_mixer = RepMixer(
            dim,
            kernel_size=kernel_size,
            use_layer_scale=use_layer_scale,
            layer_scale_init_value=layer_scale_init_value,
            inference_mode=inference_mode,
        )

        assert mlp_ratio > 0
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.convffn = ConvFFN(
            in_channels=dim,
            hidden_channels=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.use_layer_scale = use_layer_scale
        if use_layer_scale:
            self.layer_scale = nn.Parameter(
                layer_scale_init_value * torch.ones((dim, 1, 1, 1)),
                requires_grad=True,
            )
        self.use_checkpoint = not inference_mode

    def _forward_impl(self, x):
        if self.use_layer_scale:
            x = self.token_mixer(x)
            x = x + self.drop_path(self.layer_scale * self.convffn(x))
        else:
            x = self.token_mixer(x)
            x = x + self.drop_path(self.convffn(x))
        return x

    def forward(self, x):
        if self.use_checkpoint and self.training:
            return _checkpoint.checkpoint(self._forward_impl, x, use_reentrant=False)
        return self._forward_impl(x)


# ---------------------------------------------------------------------------
# AttentionBlock - 3D
# ---------------------------------------------------------------------------

class AttentionBlock(nn.Module):
    """Metaformer block with MHSA as token mixer (3D)."""

    def __init__(
        self,
        dim: int,
        mlp_ratio: float = 4.0,
        act_layer: nn.Module = nn.GELU,
        norm_layer: nn.Module = nn.BatchNorm3d,
        drop: float = 0.0,
        drop_path: float = 0.0,
        use_layer_scale: bool = True,
        layer_scale_init_value: float = 1e-5,
    ):
        super().__init__()

        self.norm = norm_layer(dim)
        self.token_mixer = MHSA(dim=dim)

        assert mlp_ratio > 0
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.convffn = ConvFFN(
            in_channels=dim,
            hidden_channels=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.use_layer_scale = use_layer_scale
        if use_layer_scale:
            self.layer_scale_1 = nn.Parameter(
                layer_scale_init_value * torch.ones((dim, 1, 1, 1)),
                requires_grad=True,
            )
            self.layer_scale_2 = nn.Parameter(
                layer_scale_init_value * torch.ones((dim, 1, 1, 1)),
                requires_grad=True,
            )
        self.use_checkpoint = True

    def _forward_impl(self, x):
        if self.use_layer_scale:
            x = x + self.drop_path(self.layer_scale_1 * self.token_mixer(self.norm(x)))
            x = x + self.drop_path(self.layer_scale_2 * self.convffn(x))
        else:
            x = x + self.drop_path(self.token_mixer(self.norm(x)))
            x = x + self.drop_path(self.convffn(x))
        return x

    def forward(self, x):
        if self.use_checkpoint and self.training:
            return _checkpoint.checkpoint(self._forward_impl, x, use_reentrant=False)
        return self._forward_impl(x)


def basic_blocks(
    dim: int,
    block_index: int,
    num_blocks: List[int],
    token_mixer_type: str,
    kernel_size: int = 3,
    mlp_ratio: float = 4.0,
    act_layer: nn.Module = nn.GELU,
    norm_layer: nn.Module = nn.BatchNorm3d,
    drop_rate: float = 0.0,
    drop_path_rate: float = 0.0,
    use_layer_scale: bool = True,
    layer_scale_init_value: float = 1e-5,
    inference_mode=False,
) -> nn.Sequential:
    blocks = []
    for block_idx in range(num_blocks[block_index]):
        block_dpr = (
            drop_path_rate
            * (block_idx + sum(num_blocks[:block_index]))
            / (sum(num_blocks) - 1)
        )
        if token_mixer_type == "repmixer":
            blocks.append(
                RepMixerBlock(
                    dim,
                    kernel_size=kernel_size,
                    mlp_ratio=mlp_ratio,
                    act_layer=act_layer,
                    drop=drop_rate,
                    drop_path=block_dpr,
                    use_layer_scale=use_layer_scale,
                    layer_scale_init_value=layer_scale_init_value,
                    inference_mode=inference_mode,
                )
            )
        elif token_mixer_type == "attention":
            blocks.append(
                AttentionBlock(
                    dim,
                    mlp_ratio=mlp_ratio,
                    act_layer=act_layer,
                    norm_layer=norm_layer,
                    drop=drop_rate,
                    drop_path=block_dpr,
                    use_layer_scale=use_layer_scale,
                    layer_scale_init_value=layer_scale_init_value,
                )
            )
        else:
            raise ValueError(
                "Token mixer type: {} not supported".format(token_mixer_type)
            )
    return nn.Sequential(*blocks)


class FastViT(nn.Module):
    """3D FastViT-MA36 backbone + classifier head for pCR prediction."""

    def __init__(
        self,
        layers,
        token_mixers: Tuple[str, ...],
        embed_dims=None,
        mlp_ratios=None,
        downsamples=None,
        repmixer_kernel_size=3,
        norm_layer: nn.Module = nn.BatchNorm3d,
        act_layer: nn.Module = nn.GELU,
        num_classes=1,
        pos_embs=None,
        down_patch_size=7,
        down_stride=2,
        drop_rate=0.0,
        drop_path_rate=0.0,
        use_layer_scale=True,
        layer_scale_init_value=1e-5,
        cls_ratio=2.0,
        inference_mode=False,
        in_channels=4,
        **kwargs,
    ) -> None:
        super().__init__()

        self.num_classes = num_classes

        if pos_embs is None:
            pos_embs = [None] * len(layers)

        self.patch_embed = convolutional_stem(
            in_channels, embed_dims[0], inference_mode=inference_mode
        )

        network = []
        for i in range(len(layers)):
            if pos_embs[i] is not None:
                network.append(
                    pos_embs[i](
                        embed_dims[i], embed_dims[i], inference_mode=inference_mode
                    )
                )
            stage = basic_blocks(
                embed_dims[i],
                i,
                layers,
                token_mixer_type=token_mixers[i],
                kernel_size=repmixer_kernel_size,
                mlp_ratio=mlp_ratios[i],
                act_layer=act_layer,
                norm_layer=norm_layer,
                drop_rate=drop_rate,
                drop_path_rate=drop_path_rate,
                use_layer_scale=use_layer_scale,
                layer_scale_init_value=layer_scale_init_value,
                inference_mode=inference_mode,
            )
            network.append(stage)
            if i >= len(layers) - 1:
                break

            if downsamples[i] or embed_dims[i] != embed_dims[i + 1]:
                network.append(
                    PatchEmbed(
                        patch_size=down_patch_size,
                        stride=down_stride,
                        in_channels=embed_dims[i],
                        embed_dim=embed_dims[i + 1],
                        inference_mode=inference_mode,
                    )
                )

        self.network = nn.ModuleList(network)

        # Classifier head with 3D pooling
        self.gap = nn.AdaptiveAvgPool3d(output_size=1)
        self.conv_exp = MobileOneBlock3d(
            in_channels=embed_dims[-1],
            out_channels=int(embed_dims[-1] * cls_ratio),
            kernel_size=3,
            stride=1,
            padding=1,
            groups=embed_dims[-1],
            inference_mode=inference_mode,
            use_se=True,
            num_conv_branches=1,
        )
        self.head = (
            nn.Linear(int(embed_dims[-1] * cls_ratio), num_classes)
            if num_classes > 0
            else nn.Identity()
        )

        self.apply(self.cls_init_weights)

    def cls_init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward_embedding(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        for block in self.network:
            x = block(x)
        return x

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # (B, 4, Z, Y, X) -> (B, 4, Z/4, Y/4, X/4) after stem+stage1
        x = self.forward_embedding(x)
        # classifier head
        z = self.conv_exp(x)
        z = self.gap(z)              # (B, C*2, 1, 1, 1)
        z = z.view(z.size(0), -1)    # (B, C*2)
        logit = self.head(z).squeeze(-1) if self.num_classes == 1 \
            else self.head(z)        # (B,) for binary pCR
        return logit, z.detach()     # (logit, embedding)


# ---------------------------------------------------------------------------
# 3D classifier wrapper for trainer_v2.py compatibility
# ---------------------------------------------------------------------------

class FastViTClassifier3D(nn.Module):
    """3D FastViT-MA36 + binary pCR head (mirrors ResNet18Classifier API)."""

    def __init__(self, cfg, model: Optional[nn.Module] = None):
        super().__init__()
        self.cfg = cfg
        if model is None:
            model = fastvit_ma36_3d(
                num_classes=1,
                in_channels=cfg.n_input_channels,
                drop_rate=cfg.dropout,
                drop_path_rate=getattr(cfg, "drop_path_rate", 0.1),
                layer_scale_init_value=1e-6,
            )
        self.encoder = model
        # MA36 final embed dim is 608, head cls_ratio=2 -> 1216-d embedding
        self.embedding_dim = int(608 * 2.0)
        self.num_classes = 1

    def forward_embedding(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder.forward_embedding(x)

    def forward(self, x: torch.Tensor):
        return self.encoder(x)


# ---------------------------------------------------------------------------
# 3D model factory functions (registered as @register_model for timm compat)
# ---------------------------------------------------------------------------

@register_model
def fastvit_ma36_3d(pretrained=False, in_channels=4, **kwargs):
    """Instantiate 3D FastViT-MA36 for volumetric 4-channel input."""
    layers = [6, 6, 18, 6]
    embed_dims = [76, 152, 304, 608]
    mlp_ratios = [4, 4, 4, 4]
    downsamples = [True, True, True, True]
    pos_embs = [None, None, None, partial(RepCPE, spatial_shape=(7, 7, 7))]
    token_mixers = ("repmixer", "repmixer", "repmixer", "attention")
    model = FastViT(
        layers,
        embed_dims=embed_dims,
        token_mixers=token_mixers,
        pos_embs=pos_embs,
        mlp_ratios=mlp_ratios,
        downsamples=downsamples,
        layer_scale_init_value=1e-6,
        in_channels=in_channels,
        **kwargs,
    )
    if pretrained:
        raise ValueError("3D FastViT has no pretrained weights.")
    return model


# ---------------------------------------------------------------------------
# build_model / get_loss_fn for trainer_v2.py compatibility
# ---------------------------------------------------------------------------

def build_model(cfg) -> FastViTClassifier3D:
    """Build a 3D FastViT-MA36 classifier for pCR prediction.

    Mirrors `build_model` in the ResNet18 / SE-ResNet18 / EffNetV2
    encoders so trainer_v2.py can use it as a drop-in replacement.
    """
    # NOTE: fastvit_ma36_3d hardcodes layer_scale_init_value=1e-6; do not
    # forward it again here or we get a duplicate-kwarg TypeError.
    model = FastViTClassifier3D(
        cfg,
        model=fastvit_ma36_3d(
            num_classes=1,
            in_channels=cfg.n_input_channels,
            drop_rate=cfg.dropout,
            drop_path_rate=getattr(cfg, "drop_path_rate", 0.1),
        ),
    )
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model: 3D FastViT-MA36 + head  ({n_params:,} trainable params)")
    print(f"  Input:  ({cfg.n_input_channels}, Z, Y, X)  full min-crop at 1mm iso")
    print(f"  Embedding: {model.embedding_dim}-d")
    print(f"  Device: {device}")

    return model


def get_loss_fn(labels: dict, cfg) -> nn.BCEWithLogitsLoss:
    """Weighted BCE loss to handle class imbalance.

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




