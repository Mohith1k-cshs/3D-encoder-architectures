"""Test-only inference for 3D SegResNetDS2 cross-dataset evaluation on HPC."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from config_hpc_common_segresnetds2 import (
    HPCGPUConfigDukeSegResNetDS2,
    HPCGPUConfigISPY1SegResNetDS2,
    HPCGPUConfigISPY2SegResNetDS2,
)
from dataset import PKMapDataset, compute_fold_stats, load_clinical_labels, pad_collate_fn
from dataset_duke import load_clinical_labels as load_duke_clinical_labels
from model import build_model


def make_cfg(dataset_name: str):
    if dataset_name == "spy1":
        return HPCGPUConfigISPY1SegResNetDS2()
    if dataset_name == "spy2":
        return HPCGPUConfigISPY2SegResNetDS2()
    if dataset_name == "duke":
        return HPCGPUConfigDukeSegResNetDS2()
    raise ValueError(f"Unknown dataset: {dataset_name}")


def discover_checkpoints(checkpoint_dataset: str):
    root = Path("/common/doutlab/Vision3D_models/3D-SegResNetDS2")
    ckpt_root = root / f"outputs_hpc_gpu_{checkpoint_dataset}"
    checkpoints = sorted(ckpt_root.glob("fold_*/best_model.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No SegResNetDS2 checkpoints found in {ckpt_root}")
    return checkpoints


def make_labels(cfg):
    if getattr(cfg, "dataset", None) == "duke":
        return load_duke_clinical_labels(cfg)
    return load_clinical_labels(cfg)


def make_loader(cfg, patient_ids, labels_by_pid, batch_size: int, num_workers: int):
    fold_stats = compute_fold_stats(patient_ids, cfg)
    dataset = PKMapDataset(
        patient_ids=patient_ids,
        labels=labels_by_pid,
        cfg=cfg,
        fold_stats=fold_stats,
        augment=False,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=bool(getattr(cfg, "pin_memory", True)),
        drop_last=False,
        collate_fn=pad_collate_fn,
    )


@torch.no_grad()
def predict_checkpoint(checkpoint_path: Path, cfg, loader, device: torch.device):
    model = build_model(cfg)
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(state, strict=True)
    model.eval()

    probs, labels, pids = [], [], []
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        logits, _ = model(image)
        batch_probs = torch.sigmoid(logits.squeeze(-1)).detach().cpu().numpy()
        probs.extend(float(x) for x in np.atleast_1d(batch_probs))
        labels.extend(int(x) for x in batch["label"].numpy())
        pids.extend(batch["patient_id"])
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
    parser = argparse.ArgumentParser(description="SegResNetDS2 test-only inference")
    parser.add_argument("--checkpoint-dataset", choices=["ispy1", "ispy2", "duke"], required=True)
    parser.add_argument("--test-dataset", choices=["ispy1", "ispy2", "duke"], required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    dataset_alias = {"ispy1": "spy1", "ispy2": "spy2", "duke": "duke"}
    cfg = make_cfg(dataset_alias[args.test_dataset])
    checkpoint_paths = discover_checkpoints(args.checkpoint_dataset)

    labels_by_pid = make_labels(cfg)
    patient_ids = list(labels_by_pid.keys())
    print(f"Found {len(patient_ids)} labeled test patients in {cfg.preprocessed_dir}")
    print(f"  pCR=1 (responders): {sum(labels_by_pid.values())},  pCR=0 (non-responders): {len(patient_ids) - sum(labels_by_pid.values())}")

    loader = make_loader(
        cfg,
        patient_ids=patient_ids,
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
            if patient_ids != observed_pids:
                raise RuntimeError("Prediction order mismatch between label map and dataloader output")
        else:
            if observed_pids != batch_pids:
                raise RuntimeError("Checkpoint predictions returned inconsistent patient order")
        fold_names.append(checkpoint_path.parent.name)
        fold_probs.append(probs)

    root = Path("/common/doutlab/Vision3D_models/3D-SegResNetDS2")
    out_dir = root / f"test_only_{args.checkpoint_dataset}_to_{args.test_dataset}"
    save_predictions(out_dir, observed_pids, observed_labels, fold_names, fold_probs)


if __name__ == "__main__":
    main()