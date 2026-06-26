"""Regenerate validated preprocessed .pt caches on HPC.

This script intentionally refuses to save invalid tensors (empty mask, NaN/Inf,
bad shape).  It is used before training so training never starts from corrupt
preprocessed files.

Examples:
    python -u preprocess_hpc_cache.py --dataset ispy1 --expected 172 --overwrite
    python -u preprocess_hpc_cache.py --dataset ispy2 --expected 982 --overwrite
    python -u preprocess_hpc_cache.py --dataset duke  --expected 279 --overwrite
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

os.environ.setdefault("PYTHONIOENCODING", "utf-8")


def _atomic_save(tensor: torch.Tensor, out: Path):
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(tensor, tmp)
    tmp.replace(out)


def _validate_tensor(img: torch.Tensor, pid: str):
    failures = []
    if not isinstance(img, torch.Tensor):
        failures.append(f"not_tensor:{type(img)}")
        return failures
    if img.ndim != 4 or img.shape[0] != 4:
        failures.append(f"bad_shape:{tuple(img.shape)}")
        return failures
    if torch.isnan(img).any():
        failures.append("NaN")
    if torch.isinf(img).any():
        failures.append("Inf")
    uniq = set(img[3].unique().round().int().tolist())
    if not uniq.issubset({0, 1}):
        failures.append(f"mask_not_binary:{sorted(uniq)}")
    mask_voxels = int((img[3] > 0.5).sum().item())
    if mask_voxels == 0:
        failures.append("mask_voxels=0")
    for ch in range(3):
        if float(img[ch].std().item()) < 1e-8:
            failures.append(f"ch{ch}_constant")
    return failures


def _setup_ispy(which: str):
    from config_hpc_common import HPCGPUConfigISPY1, HPCGPUConfigISPY2
    from dataset import _load_metadata, _load_patient, load_clinical_labels

    cfg = HPCGPUConfigISPY1() if which == "ispy1" else HPCGPUConfigISPY2()
    cache_dir = Path(cfg.preprocessed_dir)
    cfg.preprocessed_dir = None  # force raw NIfTI discovery/loading
    labels = load_clinical_labels(cfg)
    meta_df = _load_metadata(cfg)

    def load_fn(pid: str):
        return _load_patient(pid, cfg, meta_df)

    return cfg, sorted(labels), load_fn, cache_dir


def _setup_duke():
    from config_hpc_common import HPCGPUConfigDuke
    from dataset_duke import (
        _load_meta_min_crop,
        _load_meta_duke_orig,
        _load_patient,
        load_clinical_labels,
    )

    cfg = HPCGPUConfigDuke()
    cache_dir = Path(cfg.preprocessed_dir)
    cfg.preprocessed_dir = None  # force raw DCE/MAMA-MIA discovery/loading
    labels = load_clinical_labels(cfg)
    meta_min_df = _load_meta_min_crop(cfg)
    meta_org_df = _load_meta_duke_orig(cfg)

    def load_fn(pid: str):
        return _load_patient(pid, cfg, meta_min_df, meta_org_df)

    return cfg, sorted(labels), load_fn, cache_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["ispy1", "ispy2", "duke"], required=True)
    parser.add_argument("--expected", type=int, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Debug only: process first N patients")
    args = parser.parse_args()

    if args.dataset in ("ispy1", "ispy2"):
        _, pids, load_fn, cache_dir = _setup_ispy(args.dataset)
    else:
        _, pids, load_fn, cache_dir = _setup_duke()

    if args.limit:
        pids = pids[: args.limit]

    print(f"=== Regenerate cache: {args.dataset} ===")
    print(f"Patients discovered: {len(pids)}")
    print(f"Expected patients:   {args.expected}")
    print(f"Cache dir:           {cache_dir}")
    cache_dir.mkdir(parents=True, exist_ok=True)

    if len(pids) != args.expected:
        print(f"WARNING: discovered cohort count {len(pids)} != expected {args.expected}")

    if args.overwrite:
        old = list(cache_dir.glob("*.pt"))
        print(f"Removing old .pt files: {len(old)}")
        for f in old:
            f.unlink()

    rows = []
    ok = failed = 0
    t0 = time.time()
    for i, pid in enumerate(pids, 1):
        out = cache_dir / f"{pid}.pt"
        st = time.time()
        row = {"dataset": args.dataset, "pid": pid, "output": str(out)}
        try:
            img = load_fn(pid)
            failures = _validate_tensor(img, pid)
            row["shape"] = "x".join(map(str, img.shape)) if isinstance(img, torch.Tensor) else "NA"
            row["mask_voxels"] = int((img[3] > 0.5).sum().item()) if isinstance(img, torch.Tensor) and img.ndim == 4 else -1
            row["failure_reason"] = ";".join(failures)
            row["elapsed_sec"] = round(time.time() - st, 2)
            if failures:
                failed += 1
                row["saved"] = False
                print(f"[{i:4d}/{len(pids)}] FAIL {pid} {row['failure_reason']} ({row['elapsed_sec']}s)", flush=True)
            else:
                _atomic_save(img, out)
                ok += 1
                row["saved"] = True
                print(f"[{i:4d}/{len(pids)}] OK   {pid} shape={row['shape']} mask={row['mask_voxels']} ({row['elapsed_sec']}s)", flush=True)
        except Exception as exc:
            failed += 1
            row["saved"] = False
            row["failure_reason"] = repr(exc)
            row["elapsed_sec"] = round(time.time() - st, 2)
            print(f"[{i:4d}/{len(pids)}] ERR  {pid} {exc!r} ({row['elapsed_sec']}s)", flush=True)
        rows.append(row)

    report_dir = Path("/common/doutlab/Vision3D_models/3D-ResNet18/cache_regen_reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = report_dir / f"{args.dataset}_cache_regen.csv"
    import pandas as pd
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    final_count = sum(1 for _ in cache_dir.glob("*.pt"))
    summary = {
        "dataset": args.dataset,
        "expected": args.expected,
        "discovered": len(pids),
        "saved_ok": ok,
        "failed": failed,
        "final_cache_count": final_count,
        "elapsed_min": round((time.time() - t0) / 60, 2),
        "report_csv": str(csv_path),
    }
    summary_path = report_dir / f"{args.dataset}_cache_regen_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print("=== SUMMARY ===")
    print(json.dumps(summary, indent=2))

    if final_count != args.expected:
        raise SystemExit(f"ERROR: final cache count {final_count} != expected {args.expected}")
    if failed:
        raise SystemExit(f"ERROR: {failed} patients failed validation/preprocessing")


if __name__ == "__main__":
    main()
