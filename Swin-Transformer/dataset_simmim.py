"""Dataset utilities for 3D SimMIM pretraining on existing 4-channel caches."""

from __future__ import annotations

from pathlib import Path
from typing import List, Union

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from config import CFG
from dataset import augment


class SimMIMDataset3D(Dataset):
    """Loads preprocessed .pt tensors for unsupervised masked modeling."""

    def __init__(self, pt_paths: List[str], train: bool = True, use_aug: bool = True):
        self.paths = list(pt_paths)
        self.train = bool(train)
        self.use_aug = bool(use_aug)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        pid = Path(path).stem

        payload = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict):
            img = payload["image"].float()
        elif torch.is_tensor(payload):
            img = payload.float()
        else:
            raise TypeError(f"Unsupported .pt payload type for {path}: {type(payload)}")

        expected_ch = int(getattr(CFG, "IN_CHANNELS", 4))
        if img.ndim != 4 or int(img.shape[0]) != expected_ch:
            raise ValueError(f"Unexpected tensor cache shape for {path}: {tuple(img.shape)}")

        img = torch.as_tensor(img, dtype=torch.float32).contiguous()
        img[3] = (img[3] > 0.5).float()

        if self.train and self.use_aug:
            seg = (img[3] > 0.5).float()
            tumor = seg.clone()
            img, _, _ = augment(img, seg, tumor)
            img = torch.as_tensor(img, dtype=torch.float32).contiguous()
            img[3] = (img[3] > 0.5).float()

        return {
            "image": img,
            "pid": pid,
        }


def _pad_collate_variable_3d_simmim(batch):
    """Pad variable-size (C,D,H,W) tensors to max (D,H,W) in-batch."""
    images = [b["image"] for b in batch]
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
            (
                pw // 2,
                pw - pw // 2,
                ph // 2,
                ph - ph // 2,
                pd_ // 2,
                pd_ - pd_ // 2,
            ),
        )
        img[3] = (img[3] > 0.5).float()
        padded_images.append(img)

    return {
        "image": torch.stack(padded_images),
        "pid": pids,
    }


def build_simmim_loader(preprocessed_dir: Union[str, Path], batch_size: int = 1, num_workers: int = 0):
    pre_dir = Path(preprocessed_dir)
    pt_paths = sorted(str(p) for p in pre_dir.glob("*.pt"))
    if not pt_paths:
        raise RuntimeError(f"No .pt files found for SimMIM pretraining in: {pre_dir}")

    ds = SimMIMDataset3D(pt_paths, train=True, use_aug=True)
    loader = DataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=True,
        num_workers=int(num_workers),
        pin_memory=True,
        drop_last=True,
        collate_fn=_pad_collate_variable_3d_simmim,
    )
    return loader, pt_paths
