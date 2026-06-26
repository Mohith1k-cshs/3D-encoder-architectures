"""
CvT3D test-only inference for cross-dataset evaluation on shared HPC caches.

Example:
    python test_hpc_cvt3d.py --checkpoint-dataset spy2 --test-dataset spy1
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, "/common/doutlab/Vision3D_models/Swin-Transformer")
_ROOT_LOCAL = Path(__file__).resolve().parents[1]
if str(_ROOT_LOCAL) not in sys.path:
    sys.path.insert(0, str(_ROOT_LOCAL))

from model_cvt3d import build_model, count_params
from train_hpc_cvt3d import _patch_config_for_cvt


def discover_checkpoints(checkpoint_dataset: str):
    root = Path("/common/doutlab/Vision3D_models/Swin-Transformer")
    ckpt_root = root / f"outputs_hpc_gpu_cvt3d_{checkpoint_dataset}"
    checkpoints = sorted(ckpt_root.glob("cvt3d_fold*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No CvT3D checkpoints found in {ckpt_root}")
    return checkpoints


def _build_labels_from_metadata(cfg, all_files):
    meta = pd.read_csv(cfg.METADATA_CSV)
    if "pid" not in meta.columns or "pCR" not in meta.columns:
        raise ValueError(f"Metadata must contain pid,pCR columns: {cfg.METADATA_CSV}")

    if "dataset" in meta.columns and hasattr(cfg, "DATASET"):
        meta = meta[meta["dataset"].astype(str) == str(cfg.DATASET)]

    meta = meta[["pid", "pCR"]].copy()
    meta["pid"] = meta["pid"].astype(str)
    meta = meta.dropna(subset=["pCR"])
    meta["pCR"] = meta["pCR"].astype(float).round().astype(int)
    label_map = dict(zip(meta["pid"], meta["pCR"]))

    labels, pids = [], []
    for file_path in all_files:
        pid = Path(file_path).stem
        if pid in label_map:
            pids.append(pid)
            labels.append(int(label_map[pid]))

    if not pids:
        raise ValueError("No labeled patients matched PREPROCESS_DIR and METADATA_CSV")
    return np.array(labels), np.array(pids), label_map


def build_eval_set(cfg):
    preprocess_dir = getattr(cfg, "PREPROCESS_DIR", None)
    if preprocess_dir is None:
        preprocess_dir = getattr(cfg, "preprocessed_dir")
    all_files = sorted(str(p) for p in Path(preprocess_dir).glob("*.pt"))
    labels, pids, labels_by_pid = _build_labels_from_metadata(cfg, all_files)
    filtered_files = [f for f in all_files if Path(f).stem in labels_by_pid]
    labels = np.array([int(labels_by_pid[Path(f).stem]) for f in filtered_files], dtype=int)
    pids = np.array([Path(f).stem for f in filtered_files])
    return filtered_files, labels, pids, labels_by_pid


def make_loader(paths, labels_by_pid, batch_size: int, num_workers: int):
    from dataset_cvt3d import PCRDatasetCvT3D, _pad_collate_variable_3d

    dataset = PCRDatasetCvT3D(paths, train=False, labels_by_pid=labels_by_pid)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=_pad_collate_variable_3d,
    )


@torch.no_grad()
def predict_checkpoint(checkpoint_path: Path, cfg, loader, device: torch.device):
    model = build_model(cfg).to(device)
    total_params, trainable_params = count_params(model)
    print(f"=== Evaluating {checkpoint_path.stem} from {checkpoint_path} ===")
    print(f"  Model: CvT3D  (total={total_params:,}, trainable={trainable_params:,})")
    print(f"  Device: {device}")

    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(state, strict=True)
    model.eval()

    probs, labels, pids = [], [], []
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        logits = model(image)
        batch_probs = torch.sigmoid(logits).detach().cpu().numpy()
        probs.extend(float(x) for x in np.atleast_1d(batch_probs))
        labels.extend(int(x) for x in batch["label"].numpy())
        pids.extend(batch["pid"])

    return np.array(probs, dtype=float), np.array(labels, dtype=int), pids


def save_predictions(out_dir: Path, pids, labels, fold_names, fold_probs):
    out_dir.mkdir(parents=True, exist_ok=True)
    ensemble = np.mean(np.stack(fold_probs, axis=0), axis=0)
    csv_path = out_dir / "predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["patient_id", "label", *fold_names, "ensemble_mean"])
        for idx, pid in enumerate(pids):
            writer.writerow([
                pid,
                int(labels[idx]),
                *[float(probs[idx]) for probs in fold_probs],
                float(ensemble[idx]),
            ])

    per_fold_auc = {}
    for fold_name, probs in zip(fold_names, fold_probs):
        try:
            per_fold_auc[fold_name] = float(roc_auc_score(labels, probs))
        except ValueError:
            per_fold_auc[fold_name] = 0.5

    try:
        ensemble_auc = float(roc_auc_score(labels, ensemble))
    except ValueError:
        ensemble_auc = 0.5

    summary = {
        "n_patients": int(len(labels)),
        "checkpoints": fold_names,
        "ensemble_auc": ensemble_auc,
        "per_fold_auc": per_fold_auc,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved predictions: {csv_path}")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description="CvT3D test-only inference")
    parser.add_argument("--checkpoint-dataset", choices=["spy1", "spy2", "duke"], required=True)
    parser.add_argument("--test-dataset", choices=["spy1", "spy2", "duke"], required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force-tumor-crop", action="store_true")
    args = parser.parse_args()

    _patch_config_for_cvt(args.test_dataset)
    cfg = sys.modules["config"].CFG
    if args.force_tumor_crop:
        cfg.CVT_USE_FULL_VOLUME = False
    checkpoint_paths = discover_checkpoints(args.checkpoint_dataset)
    all_files, labels, expected_pids, labels_by_pid = build_eval_set(cfg)
    print(f"Found {len(all_files)} labeled test patients in {cfg.PREPROCESS_DIR}")
    print(f"  pCR=1 (responders): {int(labels.sum())},  pCR=0 (non-responders): {int((1 - labels).sum())}")
    print(f"  CVT_USE_FULL_VOLUME={bool(getattr(cfg, 'CVT_USE_FULL_VOLUME', False))}")

    loader = make_loader(
        all_files,
        labels_by_pid=labels_by_pid,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    fold_names = []
    fold_probs = []
    observed_pids = None
    observed_labels = None
    for checkpoint_path in checkpoint_paths:
        probs, batch_labels, batch_pids = predict_checkpoint(checkpoint_path, cfg, loader, device)
        if observed_pids is None:
            observed_pids = batch_pids
            observed_labels = batch_labels
            if list(expected_pids) != observed_pids:
                raise RuntimeError("Prediction order mismatch between label map and dataloader output")
        else:
            if observed_pids != batch_pids:
                raise RuntimeError("Checkpoint predictions returned inconsistent patient order")
        fold_names.append(checkpoint_path.stem.replace("cvt3d_", ""))
        fold_probs.append(probs)

    root = Path("/common/doutlab/Vision3D_models/Swin-Transformer")
    out_dir = root / f"test_only_cvt3d_{args.checkpoint_dataset}_to_{args.test_dataset}"
    save_predictions(out_dir, observed_pids, observed_labels, fold_names, fold_probs)


if __name__ == "__main__":
    main()