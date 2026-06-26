"""3D HAT_Net (Hierarchical Attention Transformer) for 4-channel pCR prediction.

Original HAT_Net is a 2D hybrid CNN-ViT (Guo et al., 2022).  This file
preserves the original 2D implementation and adds a 3D-ified variant for
volumetric breast DCE-MRI input ``(B, 4, D, H, W)`` where the 4 channels
are ``(S_pre, S_early, S_late, FTV_mask)``.

The 2D HAT_Net / _tiny / _small / _medium / _large factories remain available
for reference.  The 3D classifier used by the HPC pCR pipeline is
``HAT_Net_3D_Classifier`` and the convenience factory is
``build_hat_net_tiny_3d``.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from timm.models.layers import DropPath, trunc_normal_
from timm.models.registry import register_model
from timm.models.vision_transformer import _cfg


# ═══════════════════════════════════════════════════════════════
#  Original 2D HAT_Net (ImageNet-style, 3-channel input)
# ═══════════════════════════════════════════════════════════════

class InvertedResidual(nn.Module):
    def __init__(self, in_dim, hidden_dim=None, out_dim=None, kernel_size=3,
                 drop=0., act_layer=nn.SiLU):
        super().__init__()
        hidden_dim = hidden_dim or in_dim
        out_dim = out_dim or in_dim
        pad = (kernel_size - 1) // 2
        self.conv1 = nn.Sequential(
            nn.GroupNorm(1, in_dim, eps=1e-6),
            nn.Conv2d(in_dim, hidden_dim, 1, bias=False),
            act_layer(inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size, padding=pad, groups=hidden_dim, bias=False),
            act_layer(inplace=True)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(hidden_dim, out_dim, 1, bias=False),
            nn.GroupNorm(1, out_dim, eps=1e-6)
        )
        self.drop = nn.Dropout2d(drop, inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.drop(x)
        x = self.conv3(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, head_dim, grid_size=1, ds_ratio=1, drop=0.):
        super().__init__()
        assert dim % head_dim == 0
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        self.scale = self.head_dim ** -0.5
        self.grid_size = grid_size

        self.norm = nn.GroupNorm(1, dim, eps=1e-6)
        self.qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)
        self.proj_norm = nn.GroupNorm(1, dim, eps=1e-6)
        self.drop = nn.Dropout2d(drop, inplace=True)

        if grid_size > 1:
            self.grid_norm = nn.GroupNorm(1, dim, eps=1e-6)
            self.avg_pool = nn.AvgPool2d(ds_ratio, stride=ds_ratio)
            self.ds_norm = nn.GroupNorm(1, dim, eps=1e-6)
            self.q = nn.Conv2d(dim, dim, 1)
            self.kv = nn.Conv2d(dim, dim * 2, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        qkv = self.qkv(self.norm(x))

        if self.grid_size > 1:
            grid_h, grid_w = H // self.grid_size, W // self.grid_size
            qkv = qkv.reshape(B, 3, self.num_heads, self.head_dim, grid_h,
                self.grid_size, grid_w, self.grid_size)
            qkv = qkv.permute(1, 0, 2, 4, 6, 5, 7, 3)
            qkv = qkv.reshape(3, -1, self.grid_size * self.grid_size, self.head_dim)
            q, k, v = qkv[0], qkv[1], qkv[2]

            attn = (q * self.scale) @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            grid_x = (attn @ v).reshape(B, self.num_heads, grid_h, grid_w,
                self.grid_size, self.grid_size, self.head_dim)
            grid_x = grid_x.permute(0, 1, 6, 2, 4, 3, 5).reshape(B, C, H, W)
            grid_x = self.grid_norm(x + grid_x)

            q = self.q(grid_x).reshape(B, self.num_heads, self.head_dim, -1)
            q = q.transpose(-2, -1)
            kv = self.kv(self.ds_norm(self.avg_pool(grid_x)))
            kv = kv.reshape(B, 2, self.num_heads, self.head_dim, -1)
            kv = kv.permute(1, 0, 2, 4, 3)
            k, v = kv[0], kv[1]
        else:
            qkv = qkv.reshape(B, 3, self.num_heads, self.head_dim, -1)
            qkv = qkv.permute(1, 0, 2, 4, 3)
            q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        global_x = (attn @ v).transpose(-2, -1).reshape(B, C, H, W)
        if self.grid_size > 1:
            global_x = global_x + grid_x
        x = self.drop(self.proj(global_x))
        return x


class Block(nn.Module):
    def __init__(self, dim, head_dim, grid_size=1, ds_ratio=1, expansion=4,
                 drop=0., drop_path=0., kernel_size=3, act_layer=nn.SiLU):
        super().__init__()
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.attn = Attention(dim, head_dim, grid_size=grid_size, ds_ratio=ds_ratio, drop=drop)
        self.conv = InvertedResidual(dim, hidden_dim=dim * expansion, out_dim=dim,
            kernel_size=kernel_size, drop=drop, act_layer=act_layer)

    def forward(self, x):
        x = x + self.drop_path(self.attn(x))
        x = x + self.drop_path(self.conv(x))
        return x


class Downsample(nn.Module):
    def __init__(self, in_dim, out_dim, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv2d(in_dim, out_dim, kernel_size, padding=1, stride=2)
        self.norm = nn.GroupNorm(1, out_dim, eps=1e-6)

    def forward(self, x):
        return self.norm(self.conv(x))


class HAT_Net(nn.Module):
    def __init__(self, img_size=224, in_chans=3, num_classes=1000, dims=[64, 128, 256, 512],
                 head_dim=64, expansions=[4, 4, 6, 6], grid_sizes=[1, 1, 1, 1],
                 ds_ratios=[8, 4, 2, 1], depths=[3, 4, 8, 3], drop_rate=0.,
                 drop_path_rate=0., act_layer=nn.SiLU, kernel_sizes=[3, 3, 3, 3]):
        super().__init__()
        self.depths = depths
        self.patch_embed = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, stride=2),
            nn.GroupNorm(1, 16, eps=1e-6),
            act_layer(inplace=True),
            nn.Conv2d(16, dims[0], 3, padding=1, stride=2),
        )

        self.blocks = []
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        for stage in range(len(dims)):
            self.blocks.append(nn.ModuleList([Block(
                dims[stage], head_dim, grid_size=grid_sizes[stage], ds_ratio=ds_ratios[stage],
                expansion=expansions[stage], drop=drop_rate, drop_path=dpr[sum(depths[:stage]) + i],
                kernel_size=kernel_sizes[stage], act_layer=act_layer)
                for i in range(depths[stage])]))
        self.blocks = nn.ModuleList(self.blocks)

        self.ds2 = Downsample(dims[0], dims[1])
        self.ds3 = Downsample(dims[1], dims[2])
        self.ds4 = Downsample(dims[2], dims[3])
        self.classifier = nn.Sequential(
            nn.Dropout(0.2, inplace=True),
            nn.Linear(dims[-1], num_classes),
        )
        self.apply(self._init_weights)

    def reset_drop_path(self, drop_path_rate):
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(self.depths))]
        cur = 0
        for stage in range(len(self.blocks)):
            for idx in range(self.depths[stage]):
                self.blocks[stage][idx].drop_path.drop_prob = dpr[cur + idx]
            cur += self.depths[stage]

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d, nn.GroupNorm)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        x = self.patch_embed(x)
        for block in self.blocks[0]:
            x = block(x)
        x = self.ds2(x)
        for block in self.blocks[1]:
            x = block(x)
        x = self.ds3(x)
        for block in self.blocks[2]:
            x = block(x)
        x = self.ds4(x)
        for block in self.blocks[3]:
            x = block(x)
        x = F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
        x = self.classifier(x)
        return x


@register_model
def HAT_Net_tiny(pretrained=False, **kwargs):
    model = HAT_Net(dims=[48, 96, 240, 384], head_dim=48, expansions=[8, 8, 4, 4],
        grid_sizes=[8, 7, 7, 1], ds_ratios=[8, 4, 2, 1], depths=[2, 2, 6, 3], **kwargs)
    model.default_cfg = _cfg()
    return model


@register_model
def HAT_Net_small(pretrained=False, **kwargs):
    model = HAT_Net(dims=[64, 128, 320, 512], head_dim=64, expansions=[8, 8, 4, 4],
        grid_sizes=[8, 7, 7, 1], ds_ratios=[8, 4, 2, 1], depths=[2, 3, 8, 3], **kwargs)
    model.default_cfg = _cfg()
    return model


@register_model
def HAT_Net_medium(pretrained=False, **kwargs):
    model = HAT_Net(dims=[64, 128, 320, 512], head_dim=64, expansions=[8, 8, 4, 4],
        grid_sizes=[8, 7, 7, 1], ds_ratios=[8, 4, 2, 1], depths=[3, 6, 18, 3], kernel_sizes=[5, 3, 5, 3], **kwargs)
    model.default_cfg = _cfg()
    return model


@register_model
def HAT_Net_large(pretrained=False, **kwargs):
    model = HAT_Net(dims=[64, 128, 320, 640], head_dim=64, expansions=[8, 8, 4, 4],
        grid_sizes=[8, 7, 7, 1], ds_ratios=[8, 4, 2, 1], depths=[3, 8, 27, 3], kernel_sizes=[3, 3, 3, 3], **kwargs)
    model.default_cfg = _cfg()
    return model


# ═══════════════════════════════════════════════════════════════
#  3D HAT_Net building blocks (3D-ified versions of the above)
# ═══════════════════════════════════════════════════════════════

class InvertedResidual3D(nn.Module):
    """Inverted residual block (MobileNetV2-style) generalised to 3D."""
    def __init__(self, in_dim, hidden_dim=None, out_dim=None, kernel_size=3,
                 drop=0., act_layer=nn.SiLU):
        super().__init__()
        hidden_dim = hidden_dim or in_dim
        out_dim = out_dim or in_dim
        pad = (kernel_size - 1) // 2
        self.conv1 = nn.Sequential(
            nn.GroupNorm(1, in_dim, eps=1e-6),
            nn.Conv3d(in_dim, hidden_dim, 1, bias=False),
            act_layer(inplace=True))
        self.conv2 = nn.Sequential(
            nn.Conv3d(hidden_dim, hidden_dim, kernel_size, padding=pad,
                      groups=hidden_dim, bias=False),
            act_layer(inplace=True))
        self.conv3 = nn.Sequential(
            nn.Conv3d(hidden_dim, out_dim, 1, bias=False),
            nn.GroupNorm(1, out_dim, eps=1e-6))
        self.drop = nn.Dropout3d(drop, inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.drop(x)
        x = self.conv3(x)
        x = self.drop(x)
        return x


class Attention3D(nn.Module):
    """Hierarchical (grid + downsampled) self-attention, 3D variant.

    Operates on a 5D feature map ``(B, C, D, H, W)``. When ``grid_size > 1``
    the spatial volume is split into ``grid_size**3`` non-overlapping
    sub-volumes and intra-grid attention is computed. A second global
    attention is computed over a downsampled version of the volume
    (``avg_pool`` with ``ds_ratio``) and the two outputs are summed.
    """
    def __init__(self, dim, head_dim, grid_size=1, ds_ratio=1, drop=0.):
        super().__init__()
        assert dim % head_dim == 0
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        self.scale = self.head_dim ** -0.5
        self.grid_size = grid_size
        self.ds_ratio = ds_ratio

        self.norm = nn.GroupNorm(1, dim, eps=1e-6)
        self.qkv = nn.Conv3d(dim, dim * 3, 1)
        self.proj = nn.Conv3d(dim, dim, 1)
        self.drop = nn.Dropout3d(drop, inplace=True)

        if grid_size > 1:
            self.grid_norm = nn.GroupNorm(1, dim, eps=1e-6)
            self.avg_pool = nn.AvgPool3d(ds_ratio, stride=ds_ratio)
            self.ds_norm = nn.GroupNorm(1, dim, eps=1e-6)
            self.q = nn.Conv3d(dim, dim, 1)
            self.kv = nn.Conv3d(dim, dim * 2, 1)

    def forward(self, x):
        B, C, D, H, W = x.shape
        G = self.grid_size
        gD, gH, gW = D // G, H // G, W // G

        qkv = self.qkv(self.norm(x))

        if G > 1:
            # (B, 3*C, D, H, W) -> (B, 3, num_heads, head_dim, gD, G, gH, G, gW, G)
            qkv = qkv.reshape(B, 3, self.num_heads, self.head_dim,
                              gD, G, gH, G, gW, G)
            # -> (3, B, num_heads, gD, gH, gW, G, G, G, head_dim)
            qkv = qkv.permute(1, 0, 2, 4, 6, 8, 5, 7, 9, 3)
            # collapse batch+grid into the leading dim
            qkv = qkv.reshape(3, -1, G * G * G, self.head_dim)
            q, k, v = qkv[0], qkv[1], qkv[2]

            attn = (q * self.scale) @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            grid_x = (attn @ v).reshape(
                B, self.num_heads, gD, gH, gW, G, G, G, self.head_dim,
            )
            # interleave head_dim back, restore spatial axes -> (B, C, D, H, W)
            grid_x = grid_x.permute(0, 1, 8, 2, 5, 3, 6, 4, 7).reshape(B, C, D, H, W)
            grid_x = self.grid_norm(x + grid_x)

            q = self.q(grid_x).reshape(B, self.num_heads, self.head_dim, -1)
            q = q.transpose(-2, -1)
            kv = self.kv(self.ds_norm(self.avg_pool(grid_x)))
            kv = kv.reshape(B, 2, self.num_heads, self.head_dim, -1)
            kv = kv.permute(1, 0, 2, 4, 3)
            k, v = kv[0], kv[1]
        else:
            qkv = qkv.reshape(B, 3, self.num_heads, self.head_dim, -1)
            qkv = qkv.permute(1, 0, 2, 4, 3)
            q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        global_x = (attn @ v).transpose(-2, -1).reshape(B, C, D, H, W)
        if G > 1:
            global_x = global_x + grid_x
        x = self.drop(self.proj(global_x))
        return x


class Block3D(nn.Module):
    """HAT_Net block: hierarchical attention + inverted-residual FFN (3D)."""
    def __init__(self, dim, head_dim, grid_size=1, ds_ratio=1, expansion=4,
                 drop=0., drop_path=0., kernel_size=3, act_layer=nn.SiLU):
        super().__init__()
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.attn = Attention3D(dim, head_dim, grid_size=grid_size, ds_ratio=ds_ratio, drop=drop)
        self.conv = InvertedResidual3D(
            dim, hidden_dim=dim * expansion, out_dim=dim,
            kernel_size=kernel_size, drop=drop, act_layer=act_layer)

    def forward(self, x):
        x = x + self.drop_path(self.attn(x))
        x = x + self.drop_path(self.conv(x))
        return x


class Downsample3D(nn.Module):
    """Strided 3D conv downsampler (stride=2 in every spatial dim)."""
    def __init__(self, in_dim, out_dim, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv3d(in_dim, out_dim, kernel_size, padding=1, stride=2)
        self.norm = nn.GroupNorm(1, out_dim, eps=1e-6)

    def forward(self, x):
        return self.norm(self.conv(x))


# ═══════════════════════════════════════════════════════════════
#  3D HAT_Net backbone (parameterised; in_chans=4 default for pCR)
# ═══════════════════════════════════════════════════════════════

class HAT_Net_3D(nn.Module):
    """3D HAT_Net backbone. Mirrors the original 2D architecture but every
    spatial op is 3D.  Designed to consume ``(B, 4, D, H, W)`` 4-channel DCE
    volumes with an optional FTV mask channel.
    """
    def __init__(self, in_chans=4, num_classes=1000,
                 dims=[48, 96, 240, 384], head_dim=48,
                 expansions=[8, 8, 4, 4],
                 grid_sizes=[2, 2, 2, 1],
                 ds_ratios=[2, 2, 2, 1],
                 depths=[2, 2, 6, 3],
                 drop_rate=0., drop_path_rate=0.,
                 act_layer=nn.SiLU, kernel_sizes=[3, 3, 3, 3]):
        super().__init__()
        self.depths = list(depths)
        self.dims = list(dims)

        # Stem: 2 strided 3x3x3 convs (stride=2 each) -> 4x spatial downsample
        self.patch_embed = nn.Sequential(
            nn.Conv3d(in_chans, 16, 3, padding=1, stride=2),
            nn.GroupNorm(1, 16, eps=1e-6),
            act_layer(inplace=True),
            nn.Conv3d(16, dims[0], 3, padding=1, stride=2),
        )

        # Hierarchical attention blocks (4 stages, 3 downsample transitions)
        self.blocks = []
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        for stage in range(len(dims)):
            self.blocks.append(nn.ModuleList([Block3D(
                dims[stage], head_dim,
                grid_size=grid_sizes[stage], ds_ratio=ds_ratios[stage],
                expansion=expansions[stage], drop=drop_rate,
                drop_path=dpr[sum(depths[:stage]) + i],
                kernel_size=kernel_sizes[stage], act_layer=act_layer)
                for i in range(depths[stage])]))
        self.blocks = nn.ModuleList(self.blocks)

        self.ds2 = Downsample3D(dims[0], dims[1])
        self.ds3 = Downsample3D(dims[1], dims[2])
        self.ds4 = Downsample3D(dims[2], dims[3])

        # init weights
        self.apply(self._init_weights)

    def reset_drop_path(self, drop_path_rate):
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(self.depths))]
        cur = 0
        for stage in range(len(self.blocks)):
            for idx in range(self.depths[stage]):
                self.blocks[stage][idx].drop_path.drop_prob = dpr[cur + idx]
            cur += self.depths[stage]

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Conv3d, nn.Conv2d)):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d, nn.BatchNorm3d, nn.GroupNorm)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        x = self.patch_embed(x)
        for block in self.blocks[0]:
            x = block(x)
        x = self.ds2(x)
        for block in self.blocks[1]:
            x = block(x)
        x = self.ds3(x)
        for block in self.blocks[2]:
            x = block(x)
        x = self.ds4(x)
        for block in self.blocks[3]:
            x = block(x)
        x = F.adaptive_avg_pool3d(x, (1, 1, 1)).flatten(1)
        return x


# ═══════════════════════════════════════════════════════════════
#  3D HAT_Net Tiny classifier (used by the HPC pCR pipeline)
# ═══════════════════════════════════════════════════════════════

class HAT_Net_3D_Classifier(nn.Module):
    """HAT_Net 3D backbone + classification head for pCR prediction.

    forward(x)                    -> logit  (B,)
    forward(x, return_emb=True)   -> (projection, embedding, logit)
    """
    def __init__(self, in_channels=4,
                 dims=(48, 96, 240, 384), head_dim=48,
                 expansions=(8, 8, 4, 4),
                 grid_sizes=(2, 2, 2, 1),
                 ds_ratios=(2, 2, 2, 1),
                 depths=(2, 2, 6, 3),
                 drop_rate=0.1, drop_path_rate=0.2,
                 proj_dim=128, dropout=0.3,
                 kernel_sizes=(3, 3, 3, 3)):
        super().__init__()
        self.in_channels = in_channels
        self.backbone = HAT_Net_3D(
            in_chans=in_channels,
            dims=list(dims),
            head_dim=head_dim,
            expansions=list(expansions),
            grid_sizes=list(grid_sizes),
            ds_ratios=list(ds_ratios),
            depths=list(depths),
            drop_rate=drop_rate,
            drop_path_rate=drop_path_rate,
            kernel_sizes=list(kernel_sizes),
        )
        enc_dim = int(dims[-1])
        self.enc_dim = enc_dim
        self.norm = nn.LayerNorm(enc_dim)

        # Projection head (parity with Swin/CvT3D for future contrastive use)
        self.projection = nn.Sequential(
            nn.Linear(enc_dim, enc_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(enc_dim, proj_dim),
        )
        self.head_drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(enc_dim, 1)

    def forward(self, x, return_emb=False):
        emb = self.backbone(x)
        emb = self.norm(emb)
        logit = self.classifier(self.head_drop(emb)).squeeze(-1)
        if return_emb:
            proj = F.normalize(self.projection(emb), dim=1)
            return proj, emb, logit
        return logit


def build_hat_net_tiny_3d(in_chans=4, num_classes=1,
                          drop_rate=0.1, drop_path_rate=0.2):
    """Convenience factory: HAT_Net Tiny (3D) with the paper's tiny config
    adapted for variable-size 3D volumes.

    Notes on the grid/ds ratios: the original paper used ``grid_size=8`` in
    stage 0 of 224x224 ImageNet inputs (after the 4x stem that gives 56x56,
    so 56/8=7).  For full 3D volumes with very different sizes we shrink the
    grid factor to keep the intra-grid cell size tractable.  Headroom remains
    plentiful: the design still uses hierarchical (grid + ds) attention at
    every stage except the last.
    """
    return HAT_Net_3D_Classifier(
        in_channels=in_chans,
        dims=(48, 96, 240, 384),
        head_dim=48,
        expansions=(8, 8, 4, 4),
        grid_sizes=(2, 2, 2, 1),
        ds_ratios=(2, 2, 2, 1),
        depths=(2, 2, 6, 3),
        drop_rate=drop_rate,
        drop_path_rate=drop_path_rate,
    )


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, train


if __name__ == "__main__":
    model = build_hat_net_tiny_3d(in_chans=4, num_classes=1)
    t, tr = count_params(model)
    print(f"HAT_Net 3D Tiny  total: {t:,}  trainable: {tr:,}")
    x = torch.randn(1, 4, 32, 64, 64)
    y = model(x)
    print(f"Input:  {tuple(x.shape)}")
    print(f"Logit:  {tuple(y.shape)}")
    proj, emb, logit = model(x, return_emb=True)
    print(f"Proj:   {tuple(proj.shape)}")
    print(f"Embed:  {tuple(emb.shape)}")
    print(f"Logit2: {tuple(logit.shape)}")
