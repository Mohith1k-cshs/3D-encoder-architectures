"""ISPY-2 ResNet18 training entry point for HPC."""
import os, sys
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import sys
sys.modules.pop("dataset", None)

from config_hpc_ispy2 import HPCConfigISPY2
from trainer_v2 import run_stratified_cv

cfg = HPCConfigISPY2()

cache = cfg.preprocessed_dir
if not cache or not cache.exists():
    print(f"ERROR: cache dir not found: {cache}")
    sys.exit(1)
n = sum(1 for _ in cache.glob("*.pt"))
print(f"Cache: {n} .pt files found in {cache}")
if n == 0:
    sys.exit(1)

print("\n=== Training ISPY-2 (HPC, CPU, from .pt cache) ===")
run_stratified_cv(cfg)
