"""
Train 3D ResNet-18 on 279 Duke patients using 5-fold stratified CV.

Uses trainer_v2.py (BalancedSampler + CB-Focal + GradAccum + TTA) with
a module-level patch so trainer_v2 imports dataset_duke instead of dataset.
Duke-specific loading (raw DCE, MAMA-MIA axis-flip + crop) is in dataset_duke.py.
"""
import sys

# Patch: trainer_v2 does `from dataset import ...`; redirect to dataset_duke
import dataset_duke as _dataset_duke
sys.modules["dataset"] = _dataset_duke

from config_dgx_duke import DGXConfigDuke
from trainer_v2 import run_stratified_cv

if __name__ == "__main__":
    cfg = DGXConfigDuke()
    run_stratified_cv(cfg)
