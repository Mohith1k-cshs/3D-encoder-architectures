"""Loss-curve visualization for Swin-Transformer and CvT3D HPC runs.

Parses fold-by-fold loss/AUC trajectories from the HPC SLURM .out files
and generates per-dataset loss-curve plots (one per dataset/model pair).

The log format produced by Swin/CvT training is:

    Epoch   1/100  loss: 1.268348e-01  val_loss: 8.694022e-02  val_AUC: 0.5286
    Epoch   5/100  loss: 1.286002e-01  val_loss: 6.927490e-02  val_AUC: 0.6145
    ...
    Early stopping at epoch 27
    Best validation AUC: 0.6216

For CvT the format is:

    Epoch   1/100  train_loss=1.411546e-01  val_loss=1.491978e-01  val_auc=0.5040
    ...
    Fold 1 final AUC: 0.6100

Both formats are auto-detected.

Usage
-----
    cd Swin-Transformer
    python plot_loss_curves.py                # uses default HPC_Logs path
    python plot_loss_curves.py --logdir ../HPC_Logs
    python plot_loss_curves.py --models swin cvt3d --datasets spy1 spy2 duke
"""

from __future__ import annotations

import argparse
import io
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Force UTF-8 stdout so that we can print summary lines on Windows shells
# that default to cp1252 (PowerShell legacy code page).
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ─────────────────────────────────────────────────────────────────────────────
#  Regex patterns for Swin / CvT log formats
# ─────────────────────────────────────────────────────────────────────────────

# Swin:   Epoch   1/100  loss: 1.268348e-01  val_loss: 8.694022e-02  val_AUC: 0.5286
# (Some log dumps emit leading whitespace before "Epoch" so allow optional indent.)
SWIN_EPOCH_RE = re.compile(
    r"^\s*Epoch\s+(?P<epoch>\d+)/\d+\s+"
    r"loss:\s*(?P<loss>[-+0-9.eE]+)\s+"
    r"val_loss:\s*(?P<val_loss>[-+0-9.eE]+)\s+"
    r"val_AUC:\s*(?P<val_auc>[-+0-9.eE]+)"
)

# CvT:    Epoch   1/100  train_loss=1.411546e-01  val_loss=1.491978e-01  val_auc=0.5040
CVT_EPOCH_RE = re.compile(
    r"^\s*Epoch\s+(?P<epoch>\d+)/\d+\s+"
    r"train_loss=(?P<loss>[-+0-9.eE]+)\s+"
    r"val_loss=(?P<val_loss>[-+0-9.eE]+)\s+"
    r"val_auc=(?P<val_auc>[-+0-9.eE]+)"
)

# ResNet18 (trainer_v2.py output):
#     Epoch   1/100  train_loss=0.1930  val_loss=0.1575  val_AUC=0.5192  lr=3.40e-05  (159.7s)
# (Optional trailing "lr=... (Ns)" annotation; values are decimals not sci-notation.)
RESNET18_EPOCH_RE = re.compile(
    r"^\s*Epoch\s+(?P<epoch>\d+)/\d+\s+"
    r"train_loss=(?P<loss>[-+0-9.eE]+)\s+"
    r"val_loss=(?P<val_loss>[-+0-9.eE]+)\s+"
    r"val_AUC=(?P<val_auc>[-+0-9.eE]+)"
)

# Early stopping lines
EARLY_STOP_RE = re.compile(r"Early stopping at epoch\s+(\d+)")

# ResNet18-style early stopping: "  Early stopping at epoch 59 (best=39, AUC=0.5952)"
EARLY_STOP_PARENS_RE = re.compile(
    r"Early stopping at epoch\s+(\d+)\s+\(best=(?P<best>\d+),\s*AUC=([-+0-9.eE]+)\)"
)

# Final per-fold AUC line
FINAL_FOLD_RE = re.compile(r"Fold\s+\d+\s+final AUC:\s+([-+0-9.eE]+)")

# ResNet18 per-fold complete line:
#   Fold 1 complete: best_epoch=39, outer_AUC std=0.5952  TTA=0.6044
FOLD_COMPLETE_RE = re.compile(
    r"Fold\s+(\d+)\s+complete:\s+best_epoch=(?P<best>\d+),\s+outer_AUC\s+std=(?P<auc>[-+0-9.eE]+)\s+TTA=([-+0-9.eE]+)"
)

# Final summary
# Matches both "Mean AUC: x ± y" (Swin/CvT) and "Mean AUC (std): x ± y" (ResNet18).
MEAN_AUC_RE = re.compile(
    r"Mean AUC(?:\s+\(std\))?:\s+([-+0-9.eE]+)\s*±\s*([-+0-9.eE]+)"
)

# ResNet18 fold header:
#   FOLD 1/5  (train=217, val=55)
# (Two-space indent, extra "(train=.., val=..)" annotation.)
RESNET18_FOLD_RE = re.compile(
    r"^\s*FOLD\s+(\d+)\s*/\s*(\d+)\s+\(train=\d+,\s*val=\d+\)\s*$"
)

# ─────────────────────────────────────────────────────────────────────────────
#  Data containers
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class EpochRecord:
    epoch: int
    loss: float
    val_loss: float
    val_auc: float


@dataclass
class FoldRecord:
    fold_idx: int
    epochs: List[EpochRecord] = field(default_factory=list)
    early_stop_epoch: Optional[int] = None
    final_auc: Optional[float] = None


@dataclass
class RunRecord:
    dataset: str
    model: str
    logfile: Path
    folds: List[FoldRecord] = field(default_factory=list)
    mean_auc: Optional[float] = None
    std_auc: Optional[float] = None


# ─────────────────────────────────────────────────────────────────────────────
#  Log parsers
# ─────────────────────────────────────────────────────────────────────────────


def _parse_log(path: Path, model: str) -> RunRecord:
    """Auto-detect Swin vs CvT format and parse a single log file."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    run = RunRecord(
        dataset=path.stem.split("_")[-1] if False else "unknown",  # overwritten below
        model=model,
        logfile=path,
    )

    # Detect dataset from job id suffix on the file name (caller passes this)
    fold_re = SWIN_EPOCH_RE if model == "swin" else CVT_EPOCH_RE

    current_fold: Optional[FoldRecord] = None

    for line in text.splitlines():
        m = FOLD_RE.match(line) if False else fold_re.match(line)
        if m:
            if current_fold is None:
                current_fold = FoldRecord(fold_idx=len(run.folds) + 1)
                run.folds.append(current_fold)
            try:
                current_fold.epochs.append(
                    EpochRecord(
                        epoch=int(m.group("epoch")),
                        loss=float(m.group("loss")),
                        val_loss=float(m.group("val_loss")),
                        val_auc=float(m.group("val_auc")),
                    )
                )
            except ValueError:
                continue

        m_stop = EARLY_STOP_RE.search(line)
        if m_stop and current_fold is not None:
            try:
                current_fold.early_stop_epoch = int(m_stop.group(1))
            except ValueError:
                pass

        m_final = FINAL_FOLD_RE.search(line)
        if m_final and current_fold is not None:
            try:
                current_fold.final_auc = float(m_final.group(1))
            except ValueError:
                pass

        # Roll over to next fold when we see a new "FOLD" header
        # (Swin: '  FOLD 1/5' on its own line after a ######-block; CvT: same.)
        m_new_fold = re.search(r"^\s*FOLD\s+(\d+)\s*/\s*(\d+)\s*$", line)
        if m_new_fold:
            new_idx = int(m_new_fold.group(1))
            # Only roll over when the index advances (skip duplicates).
            if not run.folds or run.folds[-1].fold_idx != new_idx:
                current_fold = FoldRecord(fold_idx=new_idx)
                run.folds.append(current_fold)
            else:
                # Same fold header repeated: just keep the existing fold.
                current_fold = run.folds[-1]

        m_mean = MEAN_AUC_RE.search(line)
        if m_mean and run.mean_auc is None:
            try:
                run.mean_auc = float(m_mean.group(1))
                run.std_auc = float(m_mean.group(2))
            except ValueError:
                pass

    # Drop trailing empty fold if no epochs were recorded
    if run.folds and not run.folds[-1].epochs:
        run.folds.pop()

    return run


def discover_runs(logdir: Path) -> List[RunRecord]:
    """Discover Swin, CvT, and ResNet18 run logs in a directory."""
    runs: List[RunRecord] = []

    swin_files = sorted(logdir.glob("swin_swin_gpu_*.out"))
    for p in swin_files:
        ds = _infer_dataset(p)
        run = _parse_log(p, model="swin")
        run.dataset = ds
        runs.append(run)

    cvt_files = sorted(logdir.glob("cvt3d_cvt3d_gpu_*.out"))
    for p in cvt_files:
        ds = _infer_dataset(p)
        run = _parse_log(p, model="cvt3d")
        run.dataset = ds
        runs.append(run)

    resnet_files = sorted(logdir.glob("ResNet18_*_Training_Logs.txt"))
    for p in resnet_files:
        ds = _infer_resnet18_dataset(p)
        run = _parse_resnet18_log(p)
        run.dataset = ds
        runs.append(run)

    # SENet logs (same format as ResNet18, different filename prefix)
    senet_files = sorted(logdir.glob("SENet_*_Training_Logs.txt"))
    for p in senet_files:
        ds = _infer_resnet18_dataset(p)  # Same naming convention
        run = _parse_resnet18_log(p)
        run.model = "senet"
        run.dataset = ds
        runs.append(run)

    return runs


def _infer_dataset(log_path: Path) -> str:
    """Infer dataset code (spy1 / spy2 / duke) from log contents."""
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    for ds, marker in (
        ("spy1", "spy1"),
        ("spy2", "spy2"),
        ("duke", "duke"),
    ):
        if f"Dataset: {marker}" in text or f"preprocessed/{marker}" in text:
            return ds
    return "unknown"


def _infer_resnet18_dataset(log_path: Path) -> str:
    """Infer dataset code from a ResNet18 *_Training_Logs.txt filename."""
    name = log_path.stem  # e.g. "ResNet18_ISPY1_Training_Logs"
    upper = name.upper()
    if "ISPY1" in upper:
        return "spy1"
    if "ISPY2" in upper:
        return "spy2"
    if "DUKE" in upper:
        return "duke"
    return "unknown"


def _parse_resnet18_log(path: Path) -> RunRecord:
    """Parse a ResNet18 trainer_v2 .txt log file (3D-Resnet18/cache format)."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    run = RunRecord(dataset="unknown", model="resnet18", logfile=path)

    current_fold: Optional[FoldRecord] = None

    for line in text.splitlines():
        # Epoch telemetry line (4-space indent, optional lr/duration tail)
        m_ep = RESNET18_EPOCH_RE.match(line)
        if m_ep and current_fold is not None:
            try:
                current_fold.epochs.append(
                    EpochRecord(
                        epoch=int(m_ep.group("epoch")),
                        loss=float(m_ep.group("loss")),
                        val_loss=float(m_ep.group("val_loss")),
                        val_auc=float(m_ep.group("val_auc")),
                    )
                )
            except ValueError:
                continue

        # Parenthesised early stopping (ResNet18 only)
        m_stop = EARLY_STOP_PARENS_RE.search(line)
        if m_stop and current_fold is not None:
            try:
                current_fold.early_stop_epoch = int(m_stop.group(1))
            except ValueError:
                pass

        # Per-fold complete line — backstops the per-fold AUC.
        m_done = FOLD_COMPLETE_RE.search(line)
        if m_done and current_fold is not None:
            try:
                current_fold.final_auc = float(m_done.group("auc"))
            except ValueError:
                pass

        # ResNet18 fold header: "  FOLD 1/5  (train=217, val=55)"
        m_new = RESNET18_FOLD_RE.match(line)
        if m_new:
            new_idx = int(m_new.group(1))
            if not run.folds or run.folds[-1].fold_idx != new_idx:
                current_fold = FoldRecord(fold_idx=new_idx)
                run.folds.append(current_fold)
            else:
                current_fold = run.folds[-1]

        # Final mean ± std summary.
        m_mean = MEAN_AUC_RE.search(line)
        if m_mean and run.mean_auc is None:
            try:
                run.mean_auc = float(m_mean.group(1))
                run.std_auc = float(m_mean.group(2))
            except ValueError:
                pass

    if run.folds and not run.folds[-1].epochs:
        run.folds.pop()

    return run


# ─────────────────────────────────────────────────────────────────────────────
#  Plotting
# ─────────────────────────────────────────────────────────────────────────────

# Distinct colour per fold, 5 folds.
FOLD_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
DATASET_TITLES = {
    "spy1": "ISPY-1 (172 patients)",
    "spy2": "ISPY-2 (982 patients)",
    "duke": "Duke (276 patients)",
}
DATASET_COLORS = {
    "spy1": "#4472C4",
    "spy2": "#ED7D31",
    "duke": "#70AD47",
}


def _plot_loss_panel(ax, run: RunRecord, panel: str) -> None:
    """Plot a single panel: either 'loss' (train+val) or 'auc' (val AUC)."""
    for i, fold in enumerate(run.folds):
        if not fold.epochs:
            continue
        color = FOLD_COLORS[i % len(FOLD_COLORS)]
        epochs = [e.epoch for e in fold.epochs]
        label = f"Fold {fold.fold_idx}"
        if fold.early_stop_epoch is not None:
            label += f" (stop@{fold.early_stop_epoch})"
        if panel == "loss":
            train_loss = [e.loss for e in fold.epochs]
            val_loss = [e.val_loss for e in fold.epochs]
            ax.plot(epochs, train_loss, color=color, linestyle="-", linewidth=1.4, label=f"{label} train")
            ax.plot(epochs, val_loss, color=color, linestyle="--", linewidth=1.2, alpha=0.75, label=f"{label} val")
            ax.set_ylabel("Loss (focal)", fontsize=10, fontweight="bold")
            ax.set_yscale("log")
        else:  # auc
            auc = [e.val_auc for e in fold.epochs]
            ax.plot(epochs, auc, color=color, linewidth=1.6, label=label, marker="o", markersize=2.5)
            ax.set_ylabel("Validation AUC", fontsize=10, fontweight="bold")
            ax.set_ylim(0.0, 1.0)


def plot_run(run: RunRecord, outdir: Path) -> Path:
    """Generate a 1x2 figure (loss + AUC) for a single (model, dataset) run."""
    ds_color = DATASET_COLORS.get(run.dataset, "#333333")
    ds_title = DATASET_TITLES.get(run.dataset, run.dataset.upper())
    n_folds = len(run.folds)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), facecolor="white")

    for ax, panel in zip(axes, ("loss", "auc")):
        ax.set_facecolor("#fbfbfb")
        _plot_loss_panel(ax, run, panel=panel)
        ax.set_xlabel("Epoch", fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.7)
        ax.set_axisbelow(True)
        title = "Training & Validation Loss" if panel == "loss" else "Validation AUC"
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.legend(loc="best", fontsize=7, framealpha=0.9)

    mean_str = ""
    if run.mean_auc is not None and run.std_auc is not None:
        mean_str = f"   |   Mean AUC: {run.mean_auc:.4f} ± {run.std_auc:.4f}"
    fig.suptitle(
        f"{run.model.upper()} on {ds_title}  ·  {n_folds}-fold CV{mean_str}",
        fontsize=13, fontweight="bold", color=ds_color, y=1.02,
    )
    plt.tight_layout()
    out_path = outdir / f"loss_curve_{run.model}_{run.dataset}.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_model_grid(runs: List[RunRecord], outdir: Path, model: str) -> Optional[Path]:
    """Plot a 3-dataset × 2-panel grid for a single model (Swin or CvT)."""
    by_ds = {r.dataset: r for r in runs if r.model == model}
    datasets = [d for d in ("spy1", "spy2", "duke") if d in by_ds]
    if not datasets:
        return None

    fig, axes = plt.subplots(
        len(datasets), 2, figsize=(14, 4.2 * len(datasets)), facecolor="white"
    )
    if len(datasets) == 1:
        axes = np.array([axes])

    for row_i, ds in enumerate(datasets):
        run = by_ds[ds]
        for col_i, panel in enumerate(("loss", "auc")):
            ax = axes[row_i, col_i]
            ax.set_facecolor("#fbfbfb")
            _plot_loss_panel(ax, run, panel=panel)
            if col_i == 0:
                ax.set_ylabel("Loss (focal)", fontsize=10, fontweight="bold")
            else:
                ax.set_ylabel("Validation AUC", fontsize=10, fontweight="bold")
            ax.set_xlabel("Epoch", fontsize=10, fontweight="bold")
            ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.7)
            ax.set_axisbelow(True)
            title = f"{DATASET_TITLES.get(ds, ds.upper())} — "
            title += "Loss" if panel == "loss" else "Validation AUC"
            if panel == "loss":
                ax.set_yscale("log")
            else:
                ax.set_ylim(0.0, 1.0)
            mean_str = ""
            if run.mean_auc is not None and panel == "auc":
                mean_str = f"   |   Mean AUC: {run.mean_auc:.4f} ± {run.std_auc:.4f}"
            ax.set_title(title + mean_str, fontsize=11, fontweight="bold", pad=8,
                         color=DATASET_COLORS.get(ds, "#333"))
            ax.legend(loc="best", fontsize=7, framealpha=0.9)

    fig.suptitle(
        f"{model.upper()} Loss & AUC Trajectories across ISPY-1, ISPY-2, Duke",
        fontsize=14, fontweight="bold", y=1.005,
    )
    plt.tight_layout()
    out_path = outdir / f"loss_curve_{model}_all_datasets.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument(
        "--logdir",
        type=Path,
        default=Path("HPC_Logs"),
        help="Directory containing the SLURM .out log files (default: ./HPC_Logs)",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("plots"),
        help="Output directory for PNG plots (default: ./plots)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["swin", "cvt3d", "resnet18", "senet"],
        default=["swin", "cvt3d", "resnet18", "senet"],
        help="Which models to plot (default: all four)",
    )
    args = parser.parse_args()

    if not args.logdir.exists():
        print(f"ERROR: logdir not found: {args.logdir}", file=sys.stderr)
        return 1

    args.outdir.mkdir(parents=True, exist_ok=True)

    runs = discover_runs(args.logdir)
    runs = [r for r in runs if r.model in args.models]

    if not runs:
        print(f"ERROR: no Swin/CvT/ResNet18 log files found under {args.logdir}",
              file=sys.stderr)
        return 1

    # Per-run figure
    print(f"Found {len(runs)} runs under {args.logdir}:")
    for r in runs:
        n_folds = len(r.folds)
        n_epochs = sum(len(f.epochs) for f in r.folds)
        mean = f"{r.mean_auc:.4f} ± {r.std_auc:.4f}" if r.mean_auc is not None else "n/a"
        print(f"  {r.model:8s} {r.dataset:5s}  folds={n_folds}  epochs={n_epochs:4d}"
              f"  mean_AUC={mean}  ({r.logfile.name})")
        out = plot_run(r, args.outdir)
        print(f"    → saved {out}")

    # Combined per-model grid (one per model in --models).
    for model in ("swin", "cvt3d", "resnet18", "senet"):
        if model not in args.models:
            continue
        out = plot_model_grid(runs, args.outdir, model=model)
        if out is not None:
            print(f"  combined grid → {out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
