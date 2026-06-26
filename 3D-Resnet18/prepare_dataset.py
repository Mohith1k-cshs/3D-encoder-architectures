"""
prepare_dataset.py — One-time setup before running trainer_v2.py.

Creates  <output_dir>/locked_cohort.txt  with the ISPY1 patient IDs that
have all required NIfTI files on disk.  trainer_v2.py requires this file
before it can run cross-validation.

Usage
-----
    python prepare_dataset.py
"""

from pathlib import Path
import pandas as pd

try:
    from config_dgx import DGXConfig as Config
except ImportError:
    from config import Config


def prepare(cfg=None):
    if cfg is None:
        cfg = Config()

    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    # Load metadata and find available ISPY1 patients
    df = pd.read_csv(cfg.metadata_csv)
    df["pid"] = df["pid"].astype(str)
    df_ispy1 = df[df["dataset"] == "spy1"].copy()

    dce_dir  = cfg.data_root / "dce"
    mask_dir = cfg.data_root / "mask"

    available = []
    missing   = []
    for _, row in df_ispy1.iterrows():
        pid       = str(row["pid"])
        pre_file  = dce_dir  / f"{pid}_spy1_vis1_dce_aqc_{int(row['pre'])}.nii.gz"
        mask_file = mask_dir / f"{pid}_spy1_vis1_mask.nii.gz"

        if pre_file.exists() and mask_file.exists():
            available.append(pid)
        else:
            missing.append(pid)

    cohort_path = cfg.output_dir / "locked_cohort.txt"
    cohort_path.write_text("\n".join(available) + "\n")

    print(f"ISPY1 patients in metadata : {len(df_ispy1)}")
    print(f"  Found on disk            : {len(available)}")
    print(f"  Missing / skipped        : {len(missing)}")
    print(f"locked_cohort.txt written  → {cohort_path}")

    if missing:
        print("\nMissing patient IDs (first 10):")
        for pid in missing[:10]:
            print(f"  {pid}")


if __name__ == "__main__":
    prepare()
