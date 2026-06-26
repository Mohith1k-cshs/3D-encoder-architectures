"""
CvT3D dataset utilities consuming Swin preprocessed 4-channel .pt tensors.

Supports both payload styles:
  - dict with image/seg_mask/tumor_mask/label/pid
  - tensor-only image with labels supplied via labels_by_pid
"""

import random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler

from config import CFG


def extract_tumor_crop(img: torch.Tensor,
                       tumor_mask: torch.Tensor,
                       target_size=(64, 64, 64),
                       margin=10) -> torch.Tensor:
    """Crop around tumor mask bbox + margin, then trilinear-resample to target_size."""
    c, d, h, w = img.shape
    nz = torch.nonzero(tumor_mask > 0.5, as_tuple=False)

    if nz.numel() == 0:
        return F.interpolate(img.unsqueeze(0), size=target_size,
                             mode="trilinear", align_corners=False).squeeze(0)

    dmin = max(0, int(nz[:, 0].min()) - margin)
    dmax = min(d - 1, int(nz[:, 0].max()) + margin)
    hmin = max(0, int(nz[:, 1].min()) - margin)
    hmax = min(h - 1, int(nz[:, 1].max()) + margin)
    wmin = max(0, int(nz[:, 2].min()) - margin)
    wmax = min(w - 1, int(nz[:, 2].max()) + margin)

    crop = img[:, dmin:dmax + 1, hmin:hmax + 1, wmin:wmax + 1]
    crop = F.interpolate(crop.unsqueeze(0), size=target_size,
                         mode="trilinear", align_corners=False).squeeze(0)
    return crop


def random_flip3d(img, p=0.5):
    for axis in (1, 2, 3):
        if random.random() < p:
            img = torch.flip(img, [axis])
    return img


def random_rot90_3d(img):
    k = random.randint(0, 3)
    if k:
        img = torch.rot90(img, k, [2, 3])
    return img


def random_intensity(img, scale_range=(0.9, 1.1), shift_range=(-0.1, 0.1)):
    # perturb only DCE channels, preserve channel 3 mask semantics
    max_ch = min(3, img.shape[0])
    for ch in range(max_ch):
        s = random.uniform(*scale_range)
        b = random.uniform(*shift_range)
        img[ch] = img[ch] * s + b
    return img


def random_intensity_shift(img, offset=0.05):
    delta = random.uniform(-offset, offset)
    img[:3] = img[:3] + delta
    return img


def random_gaussian_noise(img, std=0.02, prob=0.3):
    if random.random() < prob:
        noise = torch.zeros_like(img)
        max_ch = min(3, img.shape[0])
        noise[:max_ch] = torch.randn_like(img[:max_ch]) * std
        img = img + noise
    return img


def random_cutout_3d(img, prob=0.3, cut_size=(12, 12, 12)):
    if random.random() < prob:
        _, d, h, w = img.shape
        cd = min(cut_size[0], d)
        ch = min(cut_size[1], h)
        cw = min(cut_size[2], w)
        d0 = random.randint(0, d - cd)
        h0 = random.randint(0, h - ch)
        w0 = random.randint(0, w - cw)
        img[:, d0:d0 + cd, h0:h0 + ch, w0:w0 + cw] = 0.0
    return img


def _aug_cfg():
    aug = getattr(CFG, "AUG", {})
    return {
        "flip_prob": float(aug.get("flip_prob", 0.5)),
        "rot90_prob": float(aug.get("rot90_prob", 0.3)),
        "affine_prob": float(aug.get("affine_prob", 0.3)),
        "affine_scale_range": float(aug.get("affine_scale_range", 0.1)),
        "intensity_shift_prob": float(aug.get("intensity_shift_prob", 0.3)),
        "intensity_shift_offset": float(aug.get("intensity_shift_offset", 0.05)),
    }


def _build_monai_aug(cfg_aug):
    from monai.transforms import Compose, RandFlipd, RandRotate90d, RandAffined

    s = cfg_aug["affine_scale_range"]
    return Compose([
        RandFlipd(keys=["image"], prob=cfg_aug["flip_prob"], spatial_axis=0),
        RandFlipd(keys=["image"], prob=cfg_aug["flip_prob"], spatial_axis=1),
        RandFlipd(keys=["image"], prob=cfg_aug["flip_prob"], spatial_axis=2),
        RandRotate90d(keys=["image"], prob=cfg_aug["rot90_prob"], max_k=3, spatial_axes=(1, 2)),
        RandAffined(
            keys=["image"],
            prob=cfg_aug["affine_prob"],
            rotate_range=(0.0, 0.0, 0.0),
            scale_range=((s, s), (s, s), (s, s)),
            mode=["bilinear"],
            padding_mode="zeros",
        ),
    ])


_MONAI_AUG = None


def augment_train(img):
    global _MONAI_AUG
    cfg_aug = _aug_cfg()

    if _MONAI_AUG is None:
        _MONAI_AUG = _build_monai_aug(cfg_aug)

    sample = {"image": img}
    sample = _MONAI_AUG(sample)
    img = sample["image"]

    if random.random() < cfg_aug["intensity_shift_prob"]:
        img = random_intensity_shift(img, offset=cfg_aug["intensity_shift_offset"])

    img[3] = (img[3] > 0.5).float()
    return img


def _pad_collate_variable_3d(batch):
    """Pad variable-size (C,D,H,W) tensors to max (D,H,W) in-batch."""
    images = [b["image"] for b in batch]
    labels = torch.stack([b["label"] for b in batch])
    pids = [b["pid"] for b in batch]

    max_d = max(img.shape[1] for img in images)
    max_h = max(img.shape[2] for img in images)
    max_w = max(img.shape[3] for img in images)

    padded_images = []
    for img in images:
        pd_ = max_d - img.shape[1]
        ph = max_h - img.shape[2]
        pw = max_w - img.shape[3]
        img = F.pad(
            img,
            (pw // 2, pw - pw // 2,
             ph // 2, ph - ph // 2,
             pd_ // 2, pd_ - pd_ // 2),
        )
        padded_images.append(img)

    return {
        "image": torch.stack(padded_images),
        "label": labels,
        "pid": pids,
    }


class PCRDatasetCvT3D(Dataset):
    def __init__(self, pt_paths, train=True, labels_by_pid=None, target_size=None, margin=None):
        self.paths = list(pt_paths)
        self.train = train
        self.labels_by_pid = labels_by_pid or {}
        self.target_size = target_size or getattr(CFG, "CVT_INPUT_SIZE", (64, 64, 64))
        self.margin = margin if margin is not None else getattr(CFG, "CVT_TUMOR_MARGIN", 10)

        self.labels = []
        self.pids = []
        for p in self.paths:
            pid = Path(p).stem
            self.pids.append(pid)
            if pid in self.labels_by_pid:
                self.labels.append(int(self.labels_by_pid[pid]))
                continue
            d = torch.load(p, map_location="cpu", weights_only=False)
            if isinstance(d, dict) and "label" in d:
                self.labels.append(int(d["label"]))
                if "pid" in d:
                    self.pids[-1] = str(d["pid"])
            else:
                raise ValueError(
                    f"No label available for {p}. Provide labels_by_pid for tensor-only caches."
                )
        self.labels = np.array(self.labels)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        pid = Path(path).stem
        data = torch.load(path, map_location="cpu", weights_only=False)

        if isinstance(data, dict):
            img = data["image"].float()
            tumor = data.get("tumor_mask", data.get("seg_mask", (img[3] > 0.5).float())).float()
            label = int(data.get("label", self.labels_by_pid.get(pid)))
            pid = str(data.get("pid", pid))
        elif torch.is_tensor(data):
            img = data.float()
            expected_ch = int(getattr(CFG, "IN_CHANNELS", 4))
            if img.ndim != 4 or img.shape[0] != expected_ch:
                raise ValueError(f"Unexpected tensor cache shape for {path}: {tuple(img.shape)}")
            tumor = (img[3] > 0.5).float()
            if pid not in self.labels_by_pid:
                raise ValueError(f"No metadata label found for tensor cache {path} (pid={pid}).")
            label = int(self.labels_by_pid[pid])
        else:
            raise TypeError(f"Unsupported .pt payload type: {type(data)}")

        use_full = bool(getattr(CFG, "CVT_USE_FULL_VOLUME", False))
        if not use_full:
            img = extract_tumor_crop(img, tumor, target_size=self.target_size, margin=self.margin)
        if self.train:
            img = augment_train(img)

        return {
            "image": img,
            "label": torch.tensor(label, dtype=torch.float32),
            "pid": pid,
        }


class BalancedSampler(Sampler):
    def __init__(self, labels):
        self.labels = np.array(labels)
        self.pos_idx = np.where(self.labels == 1)[0]
        self.neg_idx = np.where(self.labels == 0)[0]
        self.n_each = max(len(self.pos_idx), len(self.neg_idx))

    def __iter__(self):
        pos = np.random.choice(self.pos_idx, self.n_each, replace=True)
        neg = np.random.choice(self.neg_idx, self.n_each, replace=True)
        idx = np.concatenate([pos, neg])
        np.random.shuffle(idx)
        return iter(idx.tolist())

    def __len__(self):
        return 2 * self.n_each


def build_loaders_cvt(train_paths, val_paths, batch_size=None, labels_by_pid=None):
    bs = batch_size or CFG.BATCH_SIZE
    train_ds = PCRDatasetCvT3D(train_paths, train=True, labels_by_pid=labels_by_pid)
    val_ds = PCRDatasetCvT3D(val_paths, train=False, labels_by_pid=labels_by_pid)

    sampler = BalancedSampler(train_ds.labels)
    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        sampler=sampler,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
        collate_fn=_pad_collate_variable_3d,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=bs,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
        collate_fn=_pad_collate_variable_3d,
    )
    return train_loader, val_loader
