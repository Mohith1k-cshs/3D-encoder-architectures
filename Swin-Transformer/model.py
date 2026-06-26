"""
MONAI-backed 3D Swin Transformer encoder + classification head for pCR prediction.

Uses monai.networks.nets.swin_unetr.SwinTransformer as the 3D encoder
backbone, optionally initialised from self-supervised pre-trained weights
(5,050 CT scans).

References:
  [1] Hatamizadeh et al., "Swin UNETR: Swin Transformers for Semantic
      Segmentation of Brain Tumors in MRI Images," arXiv:2201.01266
  [2] Hatamizadeh et al., "Self-supervised pre-training of Swin Transformers
      for 3D medical image analysis," CVPR 2022, arXiv:2111.14791
  [3] Liu et al., "Swin Transformer," ICCV 2021, arXiv:2103.14030
"""
import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

from monai.networks.nets.swin_unetr import SwinTransformer, filter_swinunetr
from monai.apps import download_url

from config import CFG


# ═══════════════════════════════════════════════════════════════
#  Classification wrapper around MONAI SwinTransformer 3D
# ═══════════════════════════════════════════════════════════════

class SwinPCRClassifier(nn.Module):
    """
    MONAI SwinTransformer 3D encoder  +  classification head.

    forward(volume)                → logit  (B,)
    forward(volume, return_emb=T)  → (projection, embedding, logit)
    """

    def __init__(
        self,
        in_channels: int = 4,
        embed_dim: int = 48,
        patch_size: int = 2,
        depths: tuple = (2, 2, 2, 2),
        num_heads: tuple = (3, 6, 12, 24),
        window_size: tuple = (7, 7, 7),
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.1,
        attn_drop_rate: float = 0.1,
        drop_path_rate: float = 0.2,
        proj_dim: int = 128,
        dropout: float = 0.3,
        use_checkpoint: bool = False,
        pretrained: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.embed_dim = embed_dim

        # ── MONAI Swin Transformer 3D encoder ─────────────────────
        patch_sizes = (patch_size,) * 3 if isinstance(patch_size, int) else patch_size
        self.encoder = SwinTransformer(
            in_chans=in_channels,
            embed_dim=embed_dim,
            window_size=window_size,
            patch_size=patch_sizes,
            depths=depths,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=True,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            use_checkpoint=use_checkpoint,
            spatial_dims=3,
        )

        # Encoder returns 5 feature maps: [x0, x1, x2, x3, x4]
        #   x0: patch-embed       (C = embed_dim)
        #   x1: after stage 1     (C = 2*embed_dim)
        #   x2: after stage 2     (C = 4*embed_dim)
        #   x3: after stage 3     (C = 8*embed_dim)
        #   x4: bottleneck        (C = 16*embed_dim)
        self.stage_dims = [
            int(embed_dim * (2 ** i))
            for i in range(len(depths) + 1)
        ]
        # [48, 96, 192, 384, 768] for embed_dim=48

        # Masked pooling is only useful where the FTV mask still has spatial
        # support (i.e. x0, x1). At deeper stages the mask collapses and masked
        # pooling degenerates into a noisy duplicate of the global mean.
        # Use masked+global at the two shallowest stages, global only after.
        enc_dim = (
            2 * self.stage_dims[0] +   # x0: masked + global
            2 * self.stage_dims[1] +   # x1: masked + global
            self.stage_dims[2] +       # x2: global only
            self.stage_dims[3] +       # x3: global only
            self.stage_dims[4]         # x4: global only
        )
        self.enc_dim = int(enc_dim)    # 1632 for embed_dim=48

        # ── Norm + heads ──────────────────────────────────────────
        # Per-pool LayerNorm keeps each stage's scale independent. No post-
        # concat LN — concatenating LN'd vectors is already scale-balanced.
        self.pool_norms = nn.ModuleList([
            nn.LayerNorm(2 * self.stage_dims[0]),
            nn.LayerNorm(2 * self.stage_dims[1]),
            nn.LayerNorm(self.stage_dims[2]),
            nn.LayerNorm(self.stage_dims[3]),
            nn.LayerNorm(self.stage_dims[4]),
        ])
        self.norm = nn.Identity()

        # Projection head for supervised contrastive learning  [Khosla 2020]
        proj_hidden = min(512, self.enc_dim)
        self.projection = nn.Sequential(
            nn.Linear(self.enc_dim, proj_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(proj_hidden, proj_dim),
        )

        # Classification head (small init to stabilise training with a fresh
        # 1632-d input under small effective batch + dropout).
        self.head_drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.enc_dim, 1)
        nn.init.normal_(self.classifier.weight, std=0.01)
        nn.init.zeros_(self.classifier.bias)

        # ── Pre-trained SSL weights ───────────────────────────────
        if pretrained:
            self._load_pretrained()

    # ──────────────────────────────────────────────────────────────
    def _global_pool(self, feat: torch.Tensor) -> torch.Tensor:
        """Plain global average pooling over spatial dims. (B, C, d, h, w) → (B, C)."""
        return feat.mean(dim=[2, 3, 4])

    def _mask_pool_shallow(self, feat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        FTV-masked mean + global mean, for shallow stages (x0, x1) only.

        If the mask collapses (zero voxels) at this resolution, fall back to
        global mean so we never emit a zero vector.

        feat: (B, C, d, h, w)
        mask: (B, 1, D, H, W), channel-3 binary FTV mask
        Returns: (B, 2*C)  = concat[ftv_mean, global_mean]
        """
        m = F.interpolate(mask.float(), size=feat.shape[2:], mode="nearest")
        m = (m > 0.5).to(dtype=feat.dtype)

        global_mean = feat.mean(dim=[2, 3, 4])

        denom = m.sum(dim=[2, 3, 4])
        valid = denom > 0

        ftv_mean = (feat * m).sum(dim=[2, 3, 4]) / denom.clamp_min(1.0)
        ftv_mean = torch.where(valid, ftv_mean, global_mean)

        return torch.cat([ftv_mean, global_mean], dim=1)

    # ──────────────────────────────────────────────────────────────
    def _load_pretrained(self):
        """Load MONAI SSL pre-trained Swin encoder weights (5,050 CT scans).

        Ref: Hatamizadeh et al., CVPR 2022, arXiv:2111.14791
        Pre-trained with feature_size=48, in_channels=1.
        """
        url = CFG.PRETRAINED_URL
        cache_dir = os.path.join(CFG.OUTPUT_DIR, "pretrained")
        os.makedirs(cache_dir, exist_ok=True)
        weight_path = os.path.join(cache_dir, "ssl_pretrained_weights.pth")

        if not os.path.exists(weight_path):
            print("  Downloading MONAI SSL pre-trained weights …")
            download_url(url, weight_path)
        else:
            print("  Using cached SSL pre-trained weights")

        ckpt = torch.load(weight_path, map_location="cpu", weights_only=True)
        ssl_dict = ckpt["model"] if "model" in ckpt else ckpt

        # ─ Map SSL keys → SwinTransformer keys ───────────────────
        #   SSL stores:   encoder.layers1.0.0.blocks.…
        #   filter_swinunetr maps → swinViT.layers1.0.blocks.…
        #   We strip "swinViT." since our target IS the SwinTransformer.
        mapped = {}
        for k, v in ssl_dict.items():
            result = filter_swinunetr(k, v)
            if result is None:
                continue
            new_key, new_val = result
            clean_key = new_key.replace("swinViT.", "", 1)
            mapped[clean_key] = new_val

        # Skip patch_embed if in_channels != 1 (SSL trained on 1-ch CT)
        if self.in_channels != 1:
            mapped = {k: v for k, v in mapped.items()
                      if not k.startswith("patch_embed")}

        missing, unexpected = self.encoder.load_state_dict(mapped, strict=False)
        n_loaded = len(mapped) - len(unexpected)
        print(f"  SSL weights → {n_loaded} tensors loaded, "
              f"{len(missing)} missing, {len(unexpected)} unexpected")

        # Re-init patch_embed for our channel count
        if self.in_channels != 1:
            print(f"  Re-initialising patch_embed for {self.in_channels} channels")
            pe = self.encoder.patch_embed.proj
            nn.init.kaiming_normal_(pe.weight, mode="fan_out", nonlinearity="relu")
            if pe.bias is not None:
                nn.init.zeros_(pe.bias)

    def load_simmim_encoder(self, ckpt_path: str):
        """Load local SimMIM-pretrained encoder weights (no external download)."""
        ckpt_file = Path(ckpt_path)
        if not ckpt_file.exists():
            raise FileNotFoundError(f"SimMIM checkpoint not found: {ckpt_file}")

        ckpt = torch.load(str(ckpt_file), map_location="cpu", weights_only=False)

        if isinstance(ckpt, dict):
            if "encoder_state_dict" in ckpt:
                enc_state = ckpt["encoder_state_dict"]
            elif "model_state_dict" in ckpt:
                enc_state = ckpt["model_state_dict"]
            elif "state_dict" in ckpt:
                enc_state = ckpt["state_dict"]
            else:
                enc_state = ckpt
        else:
            enc_state = ckpt

        if not isinstance(enc_state, dict):
            raise TypeError(
                f"Unsupported SimMIM checkpoint payload type: {type(enc_state)}"
            )

        cleaned = {}
        for k, v in enc_state.items():
            if not torch.is_tensor(v):
                continue
            if k.startswith("encoder."):
                cleaned[k[len("encoder."):]] = v
            elif k.startswith("module.encoder."):
                cleaned[k[len("module.encoder."):]] = v
            elif k.startswith("module."):
                cleaned[k[len("module."):]] = v
            else:
                cleaned[k] = v

        if not cleaned:
            raise ValueError(f"No tensor weights found in SimMIM checkpoint: {ckpt_file}")

        missing, unexpected = self.encoder.load_state_dict(cleaned, strict=False)
        n_loaded = len(cleaned) - len(unexpected)
        print(
            f"  SimMIM encoder weights → {n_loaded} tensors loaded, "
            f"{len(missing)} missing, {len(unexpected)} unexpected"
        )

    # ──────────────────────────────────────────────────────────────
    def forward(self, x, return_emb=False):
        """x: (B, C, D, H, W) — channels are (pre, early, late, FTV mask)."""
        ftv_mask = x[:, 3:4]

        hidden = self.encoder(x, normalize=True)
        # hidden = [x0, x1, x2, x3, x4]
        #   x0/x1: highest-resolution, mask still has spatial support → use masked+global
        #   x2/x3/x4: deep stages, mask collapses → global mean only

        pooled = [
            self.pool_norms[0](self._mask_pool_shallow(hidden[0], ftv_mask)),
            self.pool_norms[1](self._mask_pool_shallow(hidden[1], ftv_mask)),
            self.pool_norms[2](self._global_pool(hidden[2])),
            self.pool_norms[3](self._global_pool(hidden[3])),
            self.pool_norms[4](self._global_pool(hidden[4])),
        ]

        emb = torch.cat(pooled, dim=1)

        logit = self.classifier(self.head_drop(emb)).squeeze(-1)

        if return_emb:
            proj = F.normalize(self.projection(emb), dim=1)
            return proj, emb, logit

        return logit


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, train


if __name__ == "__main__":
    model = SwinPCRClassifier(pretrained=False)
    t, tr = count_params(model)
    print(f"Total: {t:,}  Trainable: {tr:,}")
    x = torch.randn(1, 4, 32, 64, 64)
    proj, emb, logit = model(x, return_emb=True)
    print(f"Proj: {proj.shape}  Emb: {emb.shape}  Logit: {logit.shape}")
