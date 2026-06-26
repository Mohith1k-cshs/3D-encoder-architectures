"""HPC test-only entry point for cross-dataset 3D UMamba inference.

Default use case:
  load UMamba checkpoints trained on ISPY-1 and evaluate them on the
  labeled ISPY-2 cached cohort without any retraining.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from config_hpc_common_umamba import (
    HPCGPUConfigDukeUMamba,
    HPCGPUConfigISPY1UMamba,
    HPCGPUConfigISPY2UMamba,
)
from dataset import PKMapDataset, compute_fold_stats, load_clinical_labels, pad_collate_fn
from dataset_duke import load_clinical_labels as load_duke_clinical_labels
from model import build_model


CFG_BY_DATASET = {
    "ispy1": HPCGPUConfigISPY1UMamba,
    "ispy2": HPCGPUConfigISPY2UMamba,
    "duke": HPCGPUConfigDukeUMamba,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dataset", choices=sorted(CFG_BY_DATASET), required=True)
    parser.add_argument("--test-dataset", choices=sorted(CFG_BY_DATASET), required=True)
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=None,
        help="Directory containing fold_*/best_model.pt. Defaults to UMamba outputs for checkpoint-dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for predictions and summary JSON.",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def make_cfg(dataset_name: str, batch_size: int, num_workers: int, device: str):
    cfg = CFG_BY_DATASET[dataset_name]()
    cfg.batch_size = batch_size
    cfg.BATCH_SIZE = batch_size
    cfg.num_workers = num_workers
    cfg.device = device
    return cfg


def discover_checkpoints(checkpoint_root: Path) -> list[Path]:
    ckpts = sorted(checkpoint_root.glob("fold_*/best_model.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No fold_*/best_model.pt found under {checkpoint_root}")
    return ckpts


def make_loader(cfg):
    if cfg.dataset == "duke":
        labels = load_duke_clinical_labels(cfg)
    else:
        labels = load_clinical_labels(cfg)
    if not labels:
        raise ValueError(f"No labeled patients found for dataset={cfg.dataset}")

    patient_ids = sorted(labels.keys())
    fold_stats = compute_fold_stats(patient_ids, cfg)
    dataset = PKMapDataset(patient_ids, labels, cfg, fold_stats, augment=False)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        collate_fn=pad_collate_fn,
    )
    return dataset, loader, labels


@torch.no_grad()
def predict_checkpoint(cfg, loader: DataLoader, checkpoint_path: Path):
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = build_model(cfg)
    state = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state, strict=True)
    model = model.to(device)
    model.eval()

    all_probs = []
    all_labels = []
    all_pids = []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        logits, _ = model(images)
        probs = torch.sigmoid(logits.squeeze(-1))

        all_probs.append(probs.cpu().numpy())
        all_labels.append(batch["label"].numpy())
        all_pids.extend(batch["patient_id"])

    probs_np = np.concatenate(all_probs).ravel()
    labels_np = np.concatenate(all_labels).ravel()
    return all_pids, labels_np, probs_np


def save_predictions(output_dir: Path, patient_ids: list[str], labels_np, fold_probs: dict[str, np.ndarray]):
    output_dir.mkdir(parents=True, exist_ok=True)
    ensemble = np.mean(np.stack(list(fold_probs.values()), axis=0), axis=0)

    csv_path = output_dir / "predictions.csv"
    fieldnames = ["patient_id", "label"] + list(fold_probs.keys()) + ["ensemble_mean"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, pid in enumerate(patient_ids):
            row = {
                "patient_id": pid,
                "label": int(labels_np[idx]),
                "ensemble_mean": float(ensemble[idx]),
            }
            for fold_name, probs in fold_probs.items():
                row[fold_name] = float(probs[idx])
            writer.writerow(row)

    summary = {
        "n_patients": int(len(patient_ids)),
        "checkpoints": list(fold_probs.keys()),
    }
    try:
        summary["ensemble_auc"] = float(roc_auc_score(labels_np, ensemble))
    except ValueError:
        summary["ensemble_auc"] = None

    per_fold_auc = {}
    for fold_name, probs in fold_probs.items():
        try:
            per_fold_auc[fold_name] = float(roc_auc_score(labels_np, probs))
        except ValueError:
            per_fold_auc[fold_name] = None
    summary["per_fold_auc"] = per_fold_auc

    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved predictions: {csv_path}")
    print(json.dumps(summary, indent=2))


def main() -> None:
    args = parse_args()
    cfg = make_cfg(args.test_dataset, args.batch_size, args.num_workers, args.device)

    checkpoint_root = args.checkpoint_root
    if checkpoint_root is None:
        checkpoint_root = Path("/common/doutlab/Vision3D_models/UMamba") / f"outputs_hpc_gpu_{args.checkpoint_dataset}"
    checkpoint_root = Path(checkpoint_root)

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = (
            Path("/common/doutlab/Vision3D_models/UMamba")
            / f"test_only_{args.checkpoint_dataset}_to_{args.test_dataset}"
        )

    checkpoints = discover_checkpoints(checkpoint_root)
    dataset, loader, _ = make_loader(cfg)

    fold_probs = {}
    patient_ids_ref = None
    labels_ref = None
    for ckpt in checkpoints:
        fold_name = ckpt.parent.name
        print(f"=== Evaluating {fold_name} from {ckpt} ===")
        patient_ids, labels_np, probs_np = predict_checkpoint(cfg, loader, ckpt)
        if patient_ids_ref is None:
            patient_ids_ref = patient_ids
            labels_ref = labels_np
        else:
            if patient_ids != patient_ids_ref:
                raise RuntimeError("Patient order changed across checkpoint evaluations")
            if not np.array_equal(labels_np, labels_ref):
                raise RuntimeError("Label order changed across checkpoint evaluations")
        fold_probs[fold_name] = probs_np

    save_predictions(output_dir, patient_ids_ref, labels_ref, fold_probs)


if __name__ == "__main__":
    main()