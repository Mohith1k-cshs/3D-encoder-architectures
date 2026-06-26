"""
Local training entry point — loads from preprocessed .pt cache.

Run preprocessing first:
    python preprocess_local.py --dataset ispy1
    python preprocess_local.py --dataset ispy2
    python preprocess_local.py --dataset duke

Then train:
    python train_local.py --dataset ispy1
    python train_local.py --dataset ispy2
    python train_local.py --dataset duke
    python train_local.py --dataset all
"""
import os, sys
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
import argparse


def _check_cache(cfg, label):
    cache = cfg.preprocessed_dir
    if not cache or not cache.exists():
        print(f"ERROR [{label}]: cache dir not found: {cache}")
        print(f"  Run: python preprocess_local.py --dataset {label.lower().replace('-','')}")
        sys.exit(1)
    n = sum(1 for _ in cache.glob("*.pt"))
    if n == 0:
        print(f"ERROR [{label}]: no .pt files in {cache}")
        print(f"  Run: python preprocess_local.py --dataset {label.lower().replace('-','')}")
        sys.exit(1)
    print(f"  Cache: {n} .pt files found in {cache}")


def run_ispy1():
    from config_local_ispy1 import LocalConfigISPY1
    import sys; sys.modules.pop("dataset", None)   # ensure fresh import
    from trainer_v2 import run_stratified_cv
    cfg = LocalConfigISPY1()
    _check_cache(cfg, "ISPY-1")
    print("\n=== Training ISPY-1 (local, CPU, from .pt cache) ===")
    run_stratified_cv(cfg)


def run_ispy2():
    from config_local_ispy2 import LocalConfigISPY2
    import sys; sys.modules.pop("dataset", None)
    from trainer_v2 import run_stratified_cv
    cfg = LocalConfigISPY2()
    _check_cache(cfg, "ISPY-2")
    print("\n=== Training ISPY-2 (local, CPU, from .pt cache) ===")
    run_stratified_cv(cfg)


def run_duke():
    from config_local_duke import LocalConfigDuke
    import sys; sys.modules.pop("dataset_duke", None)
    # trainer_v2 patches sys.modules["dataset"] with dataset_duke for Duke
    from trainer_v2 import run_stratified_cv
    cfg = LocalConfigDuke()
    _check_cache(cfg, "Duke")
    print("\n=== Training Duke (local, CPU, from .pt cache) ===")
    run_stratified_cv(cfg)


RUNNERS = {"ispy1": run_ispy1, "ispy2": run_ispy2, "duke": run_duke}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["ispy1", "ispy2", "duke", "all"],
                        default="all")
    args = parser.parse_args()

    datasets = ["ispy1", "ispy2", "duke"] if args.dataset == "all" else [args.dataset]
    for ds in datasets:
        RUNNERS[ds]()
