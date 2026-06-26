"""
CvT3D model for 4-channel preprocessed breast MRI tensors.

Designed to consume Swin preprocessing outputs directly:
    image: (4, D, H, W)
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        # Keep mask in x dtype to avoid AMP promotion side-effects.
        mask = (torch.rand(shape, device=x.device) < keep).to(dtype=x.dtype)
        return x.div(keep) * mask


class ConvTokenEmbed3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int):
        super().__init__()
        padding = 0 if (kernel_size == 4 and stride == 4) else kernel_size // 2
        self.proj = nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.norm = nn.LayerNorm(out_channels)

    def forward(self, x: torch.Tensor):
        x = self.proj(x)
        b, c, d, h, w = x.shape
        spatial = (d, h, w)
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, spatial


class DWConvProj3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        pad = kernel_size // 2
        self.dw = nn.Conv3d(in_channels, in_channels, kernel_size, padding=pad,
                            groups=in_channels, bias=False)
        self.bn = nn.BatchNorm3d(in_channels)
        self.pw = nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor, spatial: Tuple[int, int, int]):
        b, n, c = x.shape
        d, h, w = spatial
        x = x.transpose(1, 2).reshape(b, c, d, h, w)
        x = F.gelu(self.bn(self.dw(x)))
        x = self.pw(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class ConvMHSA3D(nn.Module):
    def __init__(self, dim: int, num_heads: int, drop: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = DWConvProj3D(dim, dim)
        self.k_proj = DWConvProj3D(dim, dim)
        self.v_proj = DWConvProj3D(dim, dim)

        self.attn_drop = nn.Dropout(drop)
        self.out_proj = nn.Linear(dim, dim)
        self.out_drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, spatial: Tuple[int, int, int]):
        b, n, c = x.shape
        h = self.num_heads
        d = self.head_dim

        q = self.q_proj(x, spatial).reshape(b, n, h, d).transpose(1, 2)
        k = self.k_proj(x, spatial).reshape(b, n, h, d).transpose(1, 2)
        v = self.v_proj(x, spatial).reshape(b, n, h, d).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))

        out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        out = self.out_drop(self.out_proj(out))
        return out


class CvTBlock3D(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0,
                 drop_path: float = 0.0, drop: float = 0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = ConvMHSA3D(dim, num_heads, drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, dim),
            nn.Dropout(drop),
        )
        self.dp = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, spatial: Tuple[int, int, int]):
        x = x + self.dp(self.attn(self.norm1(x), spatial))
        x = x + self.dp(self.mlp(self.norm2(x)))
        return x


class CvTStage3D(nn.Module):
    def __init__(self, in_channels: int, dim: int, depth: int, num_heads: int,
                 kernel_size: int, stride: int, mlp_ratio: float,
                 drop_path_rates, drop: float):
        super().__init__()
        self.embed = ConvTokenEmbed3D(in_channels, dim, kernel_size, stride)
        self.blocks = nn.ModuleList([
            CvTBlock3D(dim, num_heads, mlp_ratio=mlp_ratio,
                       drop_path=drop_path_rates[i], drop=drop)
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor):
        tok, spatial = self.embed(x)
        for blk in self.blocks:
            tok = blk(tok, spatial)
        tok = self.norm(tok)
        b, n, c = tok.shape
        d, h, w = spatial
        feat = tok.transpose(1, 2).reshape(b, c, d, h, w)
        return feat, spatial


class CvT3DClassifier(nn.Module):
    def __init__(self,
                 in_channels: int = 4,
                 dims: Tuple[int, int, int] = (64, 128, 256),
                 depths: Tuple[int, int, int] = (1, 2, 8),
                 num_heads: Tuple[int, int, int] = (1, 4, 8),
                 mlp_ratio: float = 4.0,
                 drop_path_rate: float = 0.1,
                 dropout: float = 0.3):
        super().__init__()

        total_depth = sum(depths)
        if total_depth > 1:
            dpr = [drop_path_rate * i / (total_depth - 1) for i in range(total_depth)]
        else:
            dpr = [drop_path_rate]

        ks = (4, 3, 3)
        st = (4, 2, 2)

        self.stages = nn.ModuleList()
        in_ch = in_channels
        off = 0
        for i in range(3):
            depth_i = depths[i]
            self.stages.append(
                CvTStage3D(
                    in_channels=in_ch,
                    dim=dims[i],
                    depth=depth_i,
                    num_heads=num_heads[i],
                    kernel_size=ks[i],
                    stride=st[i],
                    mlp_ratio=mlp_ratio,
                    drop_path_rates=dpr[off:off + depth_i],
                    drop=0.0,
                )
            )
            in_ch = dims[i]
            off += depth_i

        self.head_norm = nn.LayerNorm(dims[-1])
        self.head_drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(dims[-1], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for stage in self.stages:
            x, _ = stage(x)
        feat = x.mean(dim=[2, 3, 4])
        feat = self.head_drop(self.head_norm(feat))
        return self.classifier(feat).squeeze(-1)


def build_model(cfg=None) -> CvT3DClassifier:
    if cfg is None:
        from config import CFG
        cfg = CFG
    return CvT3DClassifier(
        in_channels=getattr(cfg, "IN_CHANNELS", 4),
        dims=getattr(cfg, "CVT_DIMS", (64, 128, 256)),
        depths=getattr(cfg, "CVT_DEPTHS", (1, 2, 8)),
        num_heads=getattr(cfg, "CVT_NUM_HEADS", (1, 4, 8)),
        mlp_ratio=getattr(cfg, "CVT_MLP_RATIO", 4.0),
        drop_path_rate=getattr(cfg, "CVT_DROP_PATH_RATE", 0.1),
        dropout=getattr(cfg, "CVT_DROPOUT", 0.3),
    )


def count_params(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
