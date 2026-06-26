"""
HPC training entry point — loads from preprocessed .pt cache.

Submit via SLURM:
    sbatch run_ispy1_hpc.sh

Or run directly:
    python train_hpc.py --dataset ispy1
"""
import os, sys
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
import argparse


def _check_cache(cfg, label):
    cache = cfg.preprocessed_dir
    if not cache or not cache.exists():
        print(f"ERROR [{label}]: cache dir not found: {cache}")
        print(f"  Expected: {cache}")
        sys.exit(1)
    n = sum(1 for _ in cache.glob("*.pt"))
    if n == 0:
        print(f"ERROR [{label}]: no .pt files in {cache}")
        sys.exit(1)
    print(f"  Cache: {n} .pt files found in {cache}")


def run_ispy1():
    from config_hpc_ispy1 import HPCConfigISPY1
    sys.modules.pop("dataset", None)
    from trainer_v2 import run_stratified_cv
    cfg = HPCConfigISPY1()
    _check_cache(cfg, "ISPY-1")
    print("\n=== Training ISPY-1 (HPC, CPU, from .pt cache) ===")
    run_stratified_cv(cfg)


def run_ispy2():
    from config_hpc_ispy2 import HPCConfigISPY2
    sys.modules.pop("dataset", None)
    from trainer_v2 import run_stratified_cv
    cfg = HPCConfigISPY2()
    _check_cache(cfg, "ISPY-2")
    print("\n=== Training ISPY-2 (HPC, CPU, from .pt cache) ===")
    run_stratified_cv(cfg)


RUNNERS = {"ispy1": run_ispy1, "ispy2": run_ispy2}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["ispy1", "ispy2"], default="ispy1")
    args = parser.parse_args()
    RUNNERS[args.dataset]()
