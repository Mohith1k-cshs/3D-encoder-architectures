import argparse
import datetime
import gc
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

from convnextv2 import (
    convnextv2_atto,
    convnextv2_base,
    convnextv2_femto,
    convnextv2_huge,
    convnextv2_large,
    convnextv2_nano,
    convnextv2_pico,
    convnextv2_tiny,
)


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    if v.lower() in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got: {v}")


def init_distributed_mode(args):
    args.distributed = False
    args.rank = 0
    args.world_size = 1
    args.gpu = 0

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ["WORLD_SIZE"])
        args.gpu = int(os.environ.get("LOCAL_RANK", 0))
        args.distributed = True

    if not args.distributed:
        return

    if not torch.cuda.is_available():
        raise RuntimeError("Distributed mode requires CUDA/NCCL.")

    torch.cuda.set_device(args.gpu)
    torch.distributed.init_process_group(backend="nccl", init_method="env://")
    torch.distributed.barrier()


def is_main_process(args) -> bool:
    return args.rank == 0


class Compose3D:
    def __init__(self, transforms: Sequence):
        self.transforms = list(transforms)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        for t in self.transforms:
            x = t(x)
        return x


class RandomFlip3D:
    """Random flips over selected [C, D, H, W] dimensions."""

    def __init__(self, p: float = 0.5, dims: Iterable[int] = (3,)):
        self.p = float(p)
        self.dims = tuple(int(d) for d in dims)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        for d in self.dims:
            if torch.rand(1).item() < self.p:
                x = torch.flip(x, dims=(d,))
        return x


class CropOrPad3D:
    """Crop/pad a [C, D, H, W] tensor to a target size."""

    def __init__(self, size: Tuple[int, int, int], random_crop: bool):
        self.size = tuple(int(v) for v in size)
        self.random_crop = bool(random_crop)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        _, d, h, w = x.shape
        td, th, tw = self.size

        pad_d = max(td - d, 0)
        pad_h = max(th - h, 0)
        pad_w = max(tw - w, 0)
        if pad_d or pad_h or pad_w:
            x = F.pad(
                x,
                (
                    pad_w // 2,
                    pad_w - pad_w // 2,
                    pad_h // 2,
                    pad_h - pad_h // 2,
                    pad_d // 2,
                    pad_d - pad_d // 2,
                ),
            )

        _, d, h, w = x.shape
        td, th, tw = self.size

        def _start(cur, tgt):
            if cur == tgt:
                return 0
            if self.random_crop:
                return random.randint(0, cur - tgt)
            return (cur - tgt) // 2

        sd = _start(d, td)
        sh = _start(h, th)
        sw = _start(w, tw)
        return x[:, sd : sd + td, sh : sh + th, sw : sw + tw]


class ZScoreNormalize3D:
    """
    Per-channel z-score normalization for [C, D, H, W].

    If normalize_channels is set, only channels [0, normalize_channels)
    are normalized and the remaining channels are left unchanged.
    """

    def __init__(self, eps: float = 1e-6, normalize_channels: Optional[int] = None):
        self.eps = float(eps)
        self.normalize_channels = normalize_channels

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        y = x.clone()
        n_ch = y.shape[0] if self.normalize_channels is None else min(self.normalize_channels, y.shape[0])
        if n_ch <= 0:
            return y

        mean = y[:n_ch].mean(dim=(1, 2, 3), keepdim=True)
        std = y[:n_ch].std(dim=(1, 2, 3), keepdim=True).clamp_min(self.eps)
        y[:n_ch] = (y[:n_ch] - mean) / std
        return y


SUPPORTED_EXTENSIONS = (
    ".pt",
    ".pth",
    ".npy",
    ".npz",
    ".nii",
    ".nii.gz",
    ".h5",
    ".hdf5",
    ".dcm",
)


def _is_supported_volume_file(path: Path) -> bool:
    name = path.name.lower()
    return any(name.endswith(ext) for ext in SUPPORTED_EXTENSIONS)


def _load_pt(path: Path):
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        # Backward compatibility for older torch versions without weights_only.
        obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        for key in ("image", "volume", "data", "x"):
            if key in obj:
                return obj[key]
        raise ValueError(f"Unsupported .pt dict keys in {path}. Expected one of image/volume/data/x")
    return obj


def _load_npz(path: Path):
    arrs = np.load(path)
    keys = list(arrs.files)
    for key in ("image", "volume", "data", "x"):
        if key in arrs:
            return arrs[key]
    if len(keys) == 1:
        return arrs[keys[0]]
    raise ValueError(f"Unsupported .npz structure in {path}. Please store a single array or one of image/volume/data/x.")


def _load_h5(path: Path):
    try:
        import h5py
    except ImportError as e:
        raise ImportError(f"Loading {path} requires h5py") from e

    def _first_dataset(group):
        for key in group.keys():
            item = group[key]
            if isinstance(item, h5py.Dataset):
                return item[()]
            if isinstance(item, h5py.Group):
                child = _first_dataset(item)
                if child is not None:
                    return child
        return None

    with h5py.File(path, "r") as f:
        data = _first_dataset(f)
    if data is None:
        raise ValueError(f"No dataset found in {path}")
    return data


def _load_nifti(path: Path):
    try:
        import nibabel as nib
    except ImportError as e:
        raise ImportError(f"Loading {path} requires nibabel") from e
    return nib.load(str(path)).get_fdata(dtype=np.float32)


def _load_dicom(path: Path):
    try:
        import pydicom
    except ImportError as e:
        raise ImportError(f"Loading {path} requires pydicom") from e
    ds = pydicom.dcmread(str(path))
    return ds.pixel_array.astype(np.float32)


def load_volume(path: Path):
    name = path.name.lower()
    if name.endswith((".pt", ".pth")):
        return _load_pt(path)
    if name.endswith(".npy"):
        return np.load(path)
    if name.endswith(".npz"):
        return _load_npz(path)
    if name.endswith((".nii", ".nii.gz")):
        return _load_nifti(path)
    if name.endswith((".h5", ".hdf5")):
        return _load_h5(path)
    if name.endswith(".dcm"):
        return _load_dicom(path)
    raise ValueError(f"Unsupported file extension for {path}")


def to_cd_hw(x) -> torch.Tensor:
    x = torch.as_tensor(x)

    if x.ndim == 5 and x.shape[0] == 1:
        x = x.squeeze(0)

    if x.ndim == 2:
        x = x.unsqueeze(0).unsqueeze(0)
    elif x.ndim == 3:
        x = x.unsqueeze(0)
    elif x.ndim == 4:
        if x.shape[0] <= 8:
            pass  # [C, D, H, W]
        elif x.shape[-1] <= 8:
            x = x.permute(3, 0, 1, 2)  # [D, H, W, C] -> [C, D, H, W]
        else:
            raise ValueError(f"Ambiguous 4D volume shape {tuple(x.shape)}")
    else:
        raise ValueError(f"Expected 2D/3D/4D volume, got shape {tuple(x.shape)}")

    return x.float()


class MedicalVolumeFolderDataset(Dataset):
    """
    Dataset layout:
      data_path/
        train/
          class_a/*.pt|*.npy|*.nii.gz|...
          class_b/*.pt|*.npy|*.nii.gz|...
        val/ (optional, same structure)
    """

    def __init__(self, root: str, split: str, transform=None, in_chans: int = 1):
        self.split_dir = Path(root) / split
        if not self.split_dir.exists():
            raise FileNotFoundError(f"Split directory not found: {self.split_dir}")

        self.transform = transform
        self.in_chans = int(in_chans)

        class_dirs = sorted([p for p in self.split_dir.iterdir() if p.is_dir()])
        if not class_dirs:
            raise RuntimeError(f"No class subdirectories found in {self.split_dir}")

        self.class_to_idx = {p.name: idx for idx, p in enumerate(class_dirs)}
        self.samples: List[Tuple[Path, int]] = []

        for class_dir in class_dirs:
            class_idx = self.class_to_idx[class_dir.name]
            for fp in sorted(class_dir.rglob("*")):
                if fp.is_file() and _is_supported_volume_file(fp):
                    self.samples.append((fp, class_idx))

        if not self.samples:
            raise RuntimeError(
                f"No supported medical volume files found under {self.split_dir}. "
                f"Supported: {SUPPORTED_EXTENSIONS}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        x = to_cd_hw(load_volume(path))

        if x.shape[0] != self.in_chans:
            if x.shape[0] == 1 and self.in_chans > 1:
                x = x.repeat(self.in_chans, 1, 1, 1)
            else:
                raise ValueError(
                    f"Channel mismatch for {path}: got {x.shape[0]}, expected {self.in_chans}"
                )

        if self.transform is not None:
            x = self.transform(x)

        return x, label


def _cached_pt_files(cache_dir: Path) -> Dict[str, Path]:
    return {p.stem: p for p in sorted(cache_dir.glob("*.pt"))}


def _parse_binary_label(value) -> Optional[int]:
    text = str(value).strip()
    if text in ("", "nan", "NaN", "None", "none"):
        return None
    try:
        lbl = int(float(text))
    except ValueError:
        return None
    return lbl if lbl in (0, 1) else None


def load_clinical_labels_for_cache(
    clinical_csv: str,
    dataset_name: str,
    cache_dir: str,
    duke_include_unlabeled_as_zero: bool = True,
) -> Dict[str, int]:
    csv_path = Path(clinical_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"clinical_csv not found: {csv_path}")

    cache_path = Path(cache_dir)
    if not cache_path.exists():
        raise FileNotFoundError(f"cache_dir not found: {cache_path}")

    pid_to_file = _cached_pt_files(cache_path)
    cached_pids = set(pid_to_file.keys())
    if not cached_pids:
        raise RuntimeError(f"No .pt files found in cache_dir: {cache_path}")

    df = pd.read_csv(csv_path)
    if "pid" not in df.columns or "dataset" not in df.columns or "pCR" not in df.columns:
        raise ValueError("clinical_csv must contain columns: pid, dataset, pCR")

    df["pid"] = df["pid"].astype(str)
    rows = df[df["dataset"].astype(str).str.lower() == dataset_name.lower()]

    labels: Dict[str, int] = {}
    for _, row in rows.iterrows():
        pid = str(row["pid"])
        if pid not in cached_pids:
            continue
        lbl = _parse_binary_label(row.get("pCR", ""))
        if lbl is None:
            continue
        labels[pid] = lbl

    if dataset_name.lower() == "duke" and duke_include_unlabeled_as_zero:
        for pid in sorted(cached_pids):
            if pid not in labels:
                labels[pid] = 0

    return labels


def stratified_split_patient_ids(
    labels: Dict[str, int],
    val_ratio: float,
    seed: int,
) -> Tuple[List[str], List[str]]:
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in [0,1), got {val_ratio}")

    pids = sorted(labels.keys())
    if not pids:
        return [], []
    if val_ratio == 0.0:
        return pids, []

    rng = np.random.default_rng(seed)
    by_class: Dict[int, List[str]] = {}
    for pid in pids:
        by_class.setdefault(int(labels[pid]), []).append(pid)

    train_ids: List[str] = []
    val_ids: List[str] = []

    for cls in sorted(by_class.keys()):
        cls_pids = list(by_class[cls])
        rng.shuffle(cls_pids)
        n = len(cls_pids)
        if n <= 1:
            train_ids.extend(cls_pids)
            continue

        n_val = int(round(n * val_ratio))
        if n_val <= 0:
            n_val = 1
        if n_val >= n:
            n_val = n - 1

        val_ids.extend(cls_pids[:n_val])
        train_ids.extend(cls_pids[n_val:])

    rng.shuffle(train_ids)
    rng.shuffle(val_ids)
    return train_ids, val_ids


def stratified_kfold_patient_ids(
    labels: Dict[str, int],
    num_folds: int,
    seed: int,
) -> List[Tuple[List[str], List[str]]]:
    if num_folds < 2:
        raise ValueError(f"num_folds must be >= 2, got {num_folds}")

    pids = sorted(labels.keys())
    if len(pids) < num_folds:
        raise ValueError(
            f"Not enough labeled patients ({len(pids)}) for {num_folds}-fold CV"
        )

    y = np.array([int(labels[pid]) for pid in pids], dtype=int)
    class_counts = np.bincount(y)
    nonzero = class_counts[class_counts > 0]
    if nonzero.size == 0:
        raise ValueError("No labeled classes available for CV")
    if int(nonzero.min()) < num_folds:
        raise ValueError(
            "Cannot run stratified K-fold: smallest class has fewer samples than num_folds "
            f"(min_class_count={int(nonzero.min())}, num_folds={num_folds})"
        )

    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)
    folds: List[Tuple[List[str], List[str]]] = []
    for tr_idx, va_idx in skf.split(np.zeros(len(pids), dtype=np.int8), y):
        train_ids = [pids[i] for i in tr_idx.tolist()]
        val_ids = [pids[i] for i in va_idx.tolist()]
        folds.append((train_ids, val_ids))
    return folds


class MedicalVolumeFlatCacheDataset(Dataset):
    """Dataset over flat cache files {cache_dir}/{pid}.pt with CSV-based labels."""

    def __init__(
        self,
        cache_dir: str,
        patient_ids: Sequence[str],
        labels: Dict[str, int],
        transform=None,
        in_chans: int = 4,
    ):
        self.cache_dir = Path(cache_dir)
        if not self.cache_dir.exists():
            raise FileNotFoundError(f"cache_dir not found: {self.cache_dir}")

        self.transform = transform
        self.in_chans = int(in_chans)
        pid_to_file = _cached_pt_files(self.cache_dir)

        self.samples: List[Tuple[Path, int, str]] = []
        for pid in patient_ids:
            if pid not in labels:
                continue
            fp = pid_to_file.get(pid)
            if fp is None:
                continue
            self.samples.append((fp, int(labels[pid]), pid))

        if not self.samples:
            raise RuntimeError(
                f"No usable samples found in flat cache {self.cache_dir} for provided patient IDs"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, _pid = self.samples[idx]
        x = to_cd_hw(load_volume(path))

        if x.shape[0] != self.in_chans:
            if x.shape[0] == 1 and self.in_chans > 1:
                x = x.repeat(self.in_chans, 1, 1, 1)
            else:
                raise ValueError(
                    f"Channel mismatch for {path}: got {x.shape[0]}, expected {self.in_chans}"
                )

        if self.transform is not None:
            x = self.transform(x)

        return x, label


def pad_collate_3d(batch):
    """Pad variable-size [C, D, H, W] tensors to batch max, then stack."""
    xs = [x for x, _ in batch]
    ys = [y for _, y in batch]

    # ConvNeXtV2 uses 4 downsampling stages with total stride factors
    # D: 2*2*2*2 = 16 and H/W: 4*2*2*2 = 32.
    # Enforce minimum padded size so no batch can underflow kernel sizes.
    min_d, min_h, min_w = 16, 32, 32
    max_d = max(max(x.shape[1] for x in xs), min_d)
    max_h = max(max(x.shape[2] for x in xs), min_h)
    max_w = max(max(x.shape[3] for x in xs), min_w)

    out = []
    for x in xs:
        pd_ = max_d - x.shape[1]
        ph = max_h - x.shape[2]
        pw = max_w - x.shape[3]
        x = F.pad(
            x,
            (
                pw // 2,
                pw - pw // 2,
                ph // 2,
                ph - ph // 2,
                pd_ // 2,
                pd_ - pd_ // 2,
            ),
        )
        out.append(x)

    return torch.stack(out), torch.as_tensor(ys, dtype=torch.long)


class BalancedSampler(Sampler):
    """Over-sample minority class so each epoch sees balanced class counts."""

    def __init__(self, labels: np.ndarray):
        labels = np.asarray(labels, dtype=np.int64)
        self.pos_idx = np.where(labels == 1)[0]
        self.neg_idx = np.where(labels == 0)[0]
        if len(self.pos_idx) == 0 or len(self.neg_idx) == 0:
            raise ValueError("BalancedSampler requires both classes to be present")
        self.n_per_class = max(len(self.pos_idx), len(self.neg_idx))

    def __iter__(self):
        pos = np.random.choice(self.pos_idx, self.n_per_class, replace=True)
        neg = np.random.choice(self.neg_idx, self.n_per_class, replace=True)
        idx = np.concatenate([pos, neg])
        np.random.shuffle(idx)
        return iter(idx.tolist())

    def __len__(self):
        return 2 * self.n_per_class


class ClassBalancedFocalLoss(nn.Module):
    """
    Binary class-balanced focal loss for 2-logit classification.

    Mirrors the ResNet18 v2 strategy: use focal loss, and when a balanced
    sampler is active, disable extra class weighting to avoid double correction.
    """

    def __init__(
        self,
        n_pos: int,
        n_neg: int,
        gamma: float = 2.0,
        beta: float = 0.9999,
        label_smoothing: float = 0.0,
        use_class_weight: bool = False,
    ):
        super().__init__()
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)

        if use_class_weight:
            eff_pos = (1.0 - beta ** max(int(n_pos), 1)) / (1.0 - beta)
            eff_neg = (1.0 - beta ** max(int(n_neg), 1)) / (1.0 - beta)
            w_pos, w_neg = 1.0 / eff_pos, 1.0 / eff_neg
            s = w_pos + w_neg
            self.register_buffer("alpha_pos", torch.tensor(2.0 * w_pos / s, dtype=torch.float32))
            self.register_buffer("alpha_neg", torch.tensor(2.0 * w_neg / s, dtype=torch.float32))
        else:
            self.register_buffer("alpha_pos", torch.tensor(1.0, dtype=torch.float32))
            self.register_buffer("alpha_neg", torch.tensor(1.0, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.long().view(-1)
        ce = F.cross_entropy(
            logits,
            targets,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )

        probs = torch.softmax(logits, dim=1)
        p_t = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp_min(1e-8)
        focal = (1.0 - p_t) ** self.gamma

        alpha_t = torch.where(
            targets == 1,
            self.alpha_pos.to(logits.device),
            self.alpha_neg.to(logits.device),
        )
        return (alpha_t * focal * ce).mean()


def build_model(args):
    model_zoo = {
        "convnextv2_atto": convnextv2_atto,
        "convnextv2_femto": convnextv2_femto,
        "convnextv2_pico": convnextv2_pico,
        "convnextv2_nano": convnextv2_nano,
        "convnextv2_tiny": convnextv2_tiny,
        "convnextv2_base": convnextv2_base,
        "convnextv2_large": convnextv2_large,
        "convnextv2_huge": convnextv2_huge,
    }
    if args.model not in model_zoo:
        raise ValueError(f"Unknown model {args.model}. Available: {sorted(model_zoo)}")

    # Minimal supervised construction requested for 3D classification.
    return model_zoo[args.model](
        in_chans=args.in_chans,
        num_classes=args.num_classes,
        drop_path_rate=args.drop_path_rate,
    )


def save_checkpoint(args, epoch, model, optimizer, best_val_acc=None, best_val_auc=None):
    if not args.output_dir:
        return
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_val_acc": best_val_acc,
        "best_val_auc": best_val_auc,
        "args": vars(args),
    }
    ckpt_path = Path(args.output_dir) / f"checkpoint-{epoch:04d}.pth"
    torch.save(state, ckpt_path)


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        batch_size = y.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        total_samples += batch_size

    return {
        "loss": total_loss / max(total_samples, 1),
        "acc": total_correct / max(total_samples, 1),
    }


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        loss = criterion(logits, y)

        probs = torch.softmax(logits, dim=1)[:, 1]
        all_probs.append(probs.detach().cpu().numpy())
        all_labels.append(y.detach().cpu().numpy())

        batch_size = y.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        total_samples += batch_size

    val_auc = 0.5
    if all_probs and all_labels:
        y_true = np.concatenate(all_labels).astype(np.int64)
        y_score = np.concatenate(all_probs).astype(np.float64)
        # Match ResNet behavior: when a fold/epoch has a single class in y_true,
        # roc_auc_score is undefined, so fall back to 0.5.
        if np.unique(y_true).size >= 2:
            try:
                val_auc = float(roc_auc_score(y_true, y_score))
            except Exception:
                val_auc = 0.5

    return {
        "loss": total_loss / max(total_samples, 1),
        "acc": total_correct / max(total_samples, 1),
        "auc": val_auc,
    }


def get_args_parser():
    parser = argparse.ArgumentParser("ConvNeXtV2 3D supervised training", add_help=False)

    parser.add_argument("--batch_size", default=4, type=int, help="Per GPU batch size")
    parser.add_argument("--epochs", default=100, type=int)
    parser.add_argument("--patience", default=50, type=int)
    parser.add_argument("--model", default="convnextv2_atto", type=str, metavar="MODEL")

    parser.add_argument(
        "--input_size",
        default=(32, 224, 224),
        nargs=3,
        type=int,
        help="3D input size as D H W",
    )

    parser.add_argument("--in_chans", default=4, type=int)
    parser.add_argument("--num_classes", default=2, type=int)
    parser.add_argument("--drop_path_rate", default=0.0, type=float)

    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=1e-4)

    parser.add_argument(
        "--data_mode",
        default="flat_cache",
        choices=["flat_cache", "class_folder"],
        help="Data loading mode: flat PID cache (default) or class-folder layout",
    )
    parser.add_argument("--data_path", default="", type=str)
    parser.add_argument("--train_split", default="train", type=str)
    parser.add_argument("--val_split", default="val", type=str)

    parser.add_argument("--cache_dir", default="", type=str)
    parser.add_argument("--clinical_csv", default="", type=str)
    parser.add_argument("--dataset_name", default="spy1", choices=["spy1", "spy2", "duke"])
    parser.add_argument("--num_folds", default=5, type=int)
    parser.add_argument("--val_ratio", default=0.2, type=float)
    parser.add_argument("--split_seed", default=42, type=int)
    parser.add_argument("--duke_include_unlabeled_as_zero", type=str2bool, default=True)

    parser.add_argument(
        "--flat_cache_apply_crop_pad",
        type=str2bool,
        default=False,
        help="If false (default), keep full cached min-crop volumes and pad at batch time",
    )

    parser.add_argument("--enable_zscore", type=str2bool, default=False)
    parser.add_argument("--normalize_dce_only", type=str2bool, default=True)
    parser.add_argument("--norm_num_channels", default=3, type=int)

    parser.add_argument("--flip_prob", default=0.5, type=float)
    parser.add_argument("--flip_dims", nargs="+", type=int, default=(1, 2, 3))
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--pin_mem", type=str2bool, default=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--save_ckpt", type=str2bool, default=True)
    parser.add_argument("--save_ckpt_freq", default=1, type=int)
    parser.add_argument("--resume", default="", type=str)

    parser.add_argument("--use_balanced_sampler", type=str2bool, default=True)
    parser.add_argument("--use_cb_focal", type=str2bool, default=True)
    parser.add_argument("--focal_gamma", default=2.0, type=float)
    parser.add_argument("--cb_beta", default=0.9999, type=float)
    parser.add_argument("--focal_label_smoothing", default=0.0, type=float)

    return parser


def main(args):
    init_distributed_mode(args)

    device = torch.device(args.device)

    seed = args.seed + args.rank
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    use_crop_pad = (args.data_mode == "class_folder") or bool(args.flat_cache_apply_crop_pad)
    # Full-volume flat-cache mode uses batch-time padding with potentially varying
    # spatial shapes across iterations. cuDNN benchmark can pick unstable kernels
    # for dynamic shapes, so disable benchmark in that mode.
    cudnn.benchmark = not (args.data_mode == "flat_cache" and not use_crop_pad)

    train_tfms = []
    eval_tfms = []
    if use_crop_pad:
        train_tfms.append(CropOrPad3D(tuple(args.input_size), random_crop=True))
        eval_tfms.append(CropOrPad3D(tuple(args.input_size), random_crop=False))

    if args.flip_prob > 0:
        train_tfms.append(RandomFlip3D(p=args.flip_prob, dims=tuple(args.flip_dims)))

    if args.enable_zscore:
        norm_channels = args.norm_num_channels if args.normalize_dce_only else None
        train_tfms.append(ZScoreNormalize3D(normalize_channels=norm_channels))
        eval_tfms.append(ZScoreNormalize3D(normalize_channels=norm_channels))

    train_transform = Compose3D(train_tfms)
    eval_transform = Compose3D(eval_tfms)

    labels_map: Optional[Dict[str, int]] = None
    fold_splits: List[Tuple[List[str], List[str]]] = []

    if args.data_mode == "flat_cache":
        if not args.cache_dir:
            raise ValueError("--cache_dir is required when --data_mode flat_cache")
        if not args.clinical_csv:
            raise ValueError("--clinical_csv is required when --data_mode flat_cache")

        labels_map = load_clinical_labels_for_cache(
            clinical_csv=args.clinical_csv,
            dataset_name=args.dataset_name,
            cache_dir=args.cache_dir,
            duke_include_unlabeled_as_zero=args.duke_include_unlabeled_as_zero,
        )
        if not labels_map:
            raise RuntimeError("No labels available after cache/CSV filtering")

        if args.num_folds > 1:
            fold_splits = stratified_kfold_patient_ids(
                labels=labels_map,
                num_folds=args.num_folds,
                seed=args.split_seed,
            )
        else:
            train_pids, val_pids = stratified_split_patient_ids(
                labels=labels_map,
                val_ratio=args.val_ratio,
                seed=args.split_seed,
            )
            if not train_pids:
                raise RuntimeError("Training split is empty after stratified split")
            fold_splits = [(train_pids, val_pids)]
    else:
        if not args.data_path:
            raise ValueError("--data_path is required when --data_mode class_folder")

        dataset_train = MedicalVolumeFolderDataset(
            root=args.data_path,
            split=args.train_split,
            transform=train_transform,
            in_chans=args.in_chans,
        )

        if args.num_folds != 1:
            raise ValueError("--num_folds > 1 is currently supported only in --data_mode flat_cache")

        val_dir = Path(args.data_path) / args.val_split
        dataset_val = None
        if val_dir.exists() and any(p.is_dir() for p in val_dir.iterdir()):
            dataset_val = MedicalVolumeFolderDataset(
                root=args.data_path,
                split=args.val_split,
                transform=eval_transform,
                in_chans=args.in_chans,
            )

        fold_splits = [([], [])]

    collate_fn = None
    if args.data_mode == "flat_cache" and not use_crop_pad:
        collate_fn = pad_collate_3d

    base_output_dir = args.output_dir
    fold_best_aucs: List[float] = []
    start_time = time.time()

    if is_main_process(args):
        print(args)
        print(f"Data mode: {args.data_mode}")
        print(f"cuDNN benchmark: {cudnn.benchmark}")
        if args.data_mode == "flat_cache":
            n_total = len(labels_map or {})
            n_pos = sum(1 for v in (labels_map or {}).values() if v == 1)
            n_neg = sum(1 for v in (labels_map or {}).values() if v == 0)
            print(f"Cache dir: {args.cache_dir}")
            print(f"Clinical CSV: {args.clinical_csv}")
            print(
                f"Labeled cached cohort ({args.dataset_name}): {n_total} "
                f"(pos=1: {n_pos}, neg=0: {n_neg})"
            )
            if args.num_folds > 1:
                print(f"Cross-validation: {args.num_folds}-fold stratified (seed={args.split_seed})")
            else:
                print(f"Split seed={args.split_seed}, val_ratio={args.val_ratio}")
            if args.dataset_name == "duke":
                print(
                    "Duke unlabeled-as-zero: "
                    f"{args.duke_include_unlabeled_as_zero}"
                )
            if args.normalize_dce_only:
                if args.enable_zscore:
                    print(f"Normalization: DCE-only channels [0:{args.norm_num_channels})")
                else:
                    print("Normalization: disabled (cached tensors used as-is)")
            else:
                if args.enable_zscore:
                    print("Normalization: all channels")
                else:
                    print("Normalization: disabled (cached tensors used as-is)")
            print(f"Random flip dims: {tuple(args.flip_dims)}  (p={args.flip_prob})")
            print(
                "Flat-cache crop/pad: "
                + (f"enabled -> target {tuple(args.input_size)}" if use_crop_pad else "disabled -> full volume + batch-time pad")
            )
            print(
                "Class balancing: "
                f"balanced_sampler={args.use_balanced_sampler}, cb_focal={args.use_cb_focal}, "
                f"gamma={args.focal_gamma}, beta={args.cb_beta}, ls={args.focal_label_smoothing}"
            )

    total_folds = len(fold_splits)
    if args.data_mode == "flat_cache" and total_folds == 0:
        raise RuntimeError("No fold splits available for training")

    # Fold-level resume: collect any already-finished fold results so a crashed
    # job can restart without repeating completed folds.
    def _fold_done_path(fold_i: int) -> Optional[Path]:
        if not base_output_dir:
            return None
        return Path(base_output_dir) / f"fold_{fold_i}" / "fold_done.json"

    def _save_fold_done(fold_i: int, best_auc: Optional[float]) -> None:
        p = _fold_done_path(fold_i)
        if p is None:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump({"fold": fold_i, "best_val_auc": best_auc}, fh)

    def _load_fold_done(fold_i: int) -> Optional[float]:
        p = _fold_done_path(fold_i)
        if p is None or not p.exists():
            return None
        try:
            with open(p, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            return float(data["best_val_auc"]) if data.get("best_val_auc") is not None else None
        except Exception:
            return None

    for fold_idx in range(1, total_folds + 1):
        # --- Fold-level resume ---
        saved_auc = _load_fold_done(fold_idx)
        if saved_auc is not None:
            print(f"=== Fold {fold_idx}/{total_folds}: already done (best_val_auc={saved_auc:.4f}), skipping ===")
            fold_best_aucs.append(saved_auc)
            continue
        if args.data_mode == "flat_cache":
            train_pids, val_pids = fold_splits[fold_idx - 1]
            if not train_pids or not val_pids:
                raise RuntimeError(f"Fold {fold_idx} has empty train/val split")

            dataset_train = MedicalVolumeFlatCacheDataset(
                cache_dir=args.cache_dir,
                patient_ids=train_pids,
                labels=labels_map or {},
                transform=train_transform,
                in_chans=args.in_chans,
            )
            dataset_val = MedicalVolumeFlatCacheDataset(
                cache_dir=args.cache_dir,
                patient_ids=val_pids,
                labels=labels_map or {},
                transform=eval_transform,
                in_chans=args.in_chans,
            )
        else:
            train_pids, val_pids = [], []

        train_labels_arr = np.array([int(s[1]) for s in dataset_train.samples], dtype=np.int64)
        n_pos = int(train_labels_arr.sum())
        n_neg = int((train_labels_arr == 0).sum())
        balanced_sampler_active = False

        if args.distributed:
            train_sampler = torch.utils.data.DistributedSampler(
                dataset_train, num_replicas=args.world_size, rank=args.rank, shuffle=True, seed=args.seed + fold_idx
            )
            val_sampler = (
                torch.utils.data.DistributedSampler(
                    dataset_val, num_replicas=args.world_size, rank=args.rank, shuffle=False
                )
                if dataset_val is not None
                else None
            )
            if args.use_balanced_sampler and is_main_process(args):
                print("Distributed mode: BalancedSampler disabled; using DistributedSampler.")
        else:
            if args.use_balanced_sampler and n_pos > 0 and n_neg > 0:
                train_sampler = BalancedSampler(train_labels_arr)
                balanced_sampler_active = True
            else:
                train_sampler = None
            val_sampler = None

        data_loader_train = DataLoader(
            dataset_train,
            batch_size=args.batch_size,
            sampler=train_sampler,
            shuffle=train_sampler is None,
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            drop_last=True,
            collate_fn=collate_fn,
        )

        data_loader_val = None
        if dataset_val is not None:
            data_loader_val = DataLoader(
                dataset_val,
                batch_size=args.batch_size,
                sampler=val_sampler,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=args.pin_mem,
                drop_last=False,
                collate_fn=collate_fn,
            )

        model = build_model(args).to(device)
        if args.distributed:
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        if args.use_cb_focal and n_pos > 0 and n_neg > 0:
            criterion = ClassBalancedFocalLoss(
                n_pos=n_pos,
                n_neg=n_neg,
                gamma=args.focal_gamma,
                beta=args.cb_beta,
                label_smoothing=args.focal_label_smoothing,
                use_class_weight=not balanced_sampler_active,
            ).to(device)
            loss_name = "ClassBalancedFocalLoss"
        else:
            criterion = nn.CrossEntropyLoss()
            loss_name = "CrossEntropyLoss"

        start_epoch = 0
        best_val_acc = None
        best_val_auc = None
        best_val_loss = None
        epochs_without_improve = 0

        if args.resume:
            ckpt = torch.load(args.resume, map_location="cpu")
            model.load_state_dict(ckpt["model"], strict=True)
            optimizer.load_state_dict(ckpt["optimizer"])
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            best_val_acc = ckpt.get("best_val_acc", None)
            best_val_auc = ckpt.get("best_val_auc", None)

        fold_output_dir = base_output_dir
        if base_output_dir:
            fold_output_dir = (
                str(Path(base_output_dir) / f"fold_{fold_idx}")
                if total_folds > 1
                else base_output_dir
            )
        args.output_dir = fold_output_dir

        n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if is_main_process(args):
            print(f"=== Fold {fold_idx}/{total_folds} ===")
            print(f"Train samples: {len(dataset_train)}")
            if dataset_val is not None:
                print(f"Val samples: {len(dataset_val)}")
            print(f"Train class counts: pos=1:{n_pos}, neg=0:{n_neg}")
            if balanced_sampler_active:
                print(
                    "BalancedSampler: "
                    f"{len(train_sampler)} idx/epoch ({train_sampler.n_per_class} per class)"
                )
            else:
                print("BalancedSampler: disabled")
            print(f"Loss: {loss_name}")
            print(f"Model: {args.model}")
            print(f"Number of params: {n_parameters}")

        for epoch in range(start_epoch, args.epochs):
            if args.distributed and hasattr(data_loader_train, "sampler"):
                data_loader_train.sampler.set_epoch(epoch)

            train_stats = train_one_epoch(model, data_loader_train, optimizer, criterion, device)

            val_stats = None
            if data_loader_val is not None:
                try:
                    val_stats = evaluate(model, data_loader_val, criterion, device)
                except RuntimeError as _eval_err:
                    # A CUDA error during validation (e.g. illegal memory access)
                    # corrupts the CUDA context for the current fold. Flush the
                    # allocator, log the error, and break out of this fold so the
                    # fold-done file is NOT written — the fold will be retried on
                    # the next job run via fold-level resume.
                    print(
                        f"[Fold {fold_idx} epoch {epoch}] evaluate() raised RuntimeError: {_eval_err}. "
                        "Aborting this fold; it will be retried on restart."
                    )
                    torch.cuda.empty_cache()
                    gc.collect()
                    break

            if is_main_process(args):
                log_stats = {
                    "fold": fold_idx,
                    "epoch": epoch,
                    "n_parameters": n_parameters,
                    "train_loss": train_stats["loss"],
                    "train_acc": train_stats["acc"],
                }
                if val_stats is not None:
                    log_stats.update(
                        {
                            "val_loss": val_stats["loss"],
                            "val_acc": val_stats["acc"],
                            "val_auc": val_stats["auc"],
                        }
                    )

                print(json.dumps(log_stats))

                if args.output_dir:
                    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
                    with open(Path(args.output_dir) / "log.txt", "a", encoding="utf-8") as f:
                        f.write(json.dumps(log_stats) + "\n")

                if args.save_ckpt and args.output_dir and ((epoch + 1) % args.save_ckpt_freq == 0 or epoch + 1 == args.epochs):
                    model_to_save = model.module if hasattr(model, "module") else model
                    save_checkpoint(
                        args,
                        epoch,
                        model_to_save,
                        optimizer,
                        best_val_acc=best_val_acc,
                        best_val_auc=best_val_auc,
                    )

                if val_stats is not None:
                    best_val_acc = val_stats["acc"] if best_val_acc is None else max(best_val_acc, val_stats["acc"])
                    if best_val_auc is None or val_stats["auc"] > best_val_auc:
                        best_val_auc = val_stats["auc"]

                    if best_val_loss is None or val_stats["loss"] < best_val_loss:
                        best_val_loss = val_stats["loss"]
                        epochs_without_improve = 0
                    else:
                        epochs_without_improve += 1

                if val_stats is not None and args.patience > 0 and epochs_without_improve >= args.patience:
                    print(
                        f"Early stopping at epoch {epoch}: "
                        f"no val_loss improvement for {epochs_without_improve} epochs "
                        f"(patience={args.patience})"
                    )
                    break

        if best_val_auc is not None:
            fold_best_aucs.append(float(best_val_auc))
            _save_fold_done(fold_idx, float(best_val_auc))

        # --- Free GPU memory before starting the next fold ---
        # Without explicit deletion + empty_cache, the previous model stays on GPU
        # long enough to overlap with the new model allocation, causing cumulative
        # memory fragmentation that eventually triggers CUDA illegal memory access.
        try:
            del model
        except NameError:
            pass
        try:
            del optimizer
        except NameError:
            pass
        try:
            del criterion
        except NameError:
            pass
        try:
            del data_loader_train, data_loader_val
        except NameError:
            pass
        try:
            del dataset_train, dataset_val
        except NameError:
            pass
        torch.cuda.empty_cache()
        gc.collect()

    args.output_dir = base_output_dir

    if is_main_process(args):
        if fold_best_aucs:
            cv_mean = float(np.mean(fold_best_aucs))
            cv_std = float(np.std(fold_best_aucs, ddof=1)) if len(fold_best_aucs) > 1 else 0.0
            cv_summary = {
                "num_folds": total_folds,
                "fold_best_val_auc": fold_best_aucs,
                "mean_best_val_auc": cv_mean,
                "std_best_val_auc": cv_std,
            }
            print(json.dumps({"cv_summary": cv_summary}))
            if base_output_dir:
                Path(base_output_dir).mkdir(parents=True, exist_ok=True)
                with open(Path(base_output_dir) / "cv_summary.json", "w", encoding="utf-8") as f:
                    json.dump(cv_summary, f, indent=2)

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print(f"Training time {total_time_str}")

    if args.distributed:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    parser = get_args_parser()
    args = parser.parse_args()
    main(args)