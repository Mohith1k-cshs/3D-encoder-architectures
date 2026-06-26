"""
Train 3D ResNet-50 on 276 Duke patients using 5-fold stratified CV.

Patches sys.modules so trainer_v2 uses:
  - dataset_duke  (Duke-specific DCE + MAMA-MIA loading) instead of dataset
  - model_50      (ResNet50 classifier)                   instead of model
requiring zero changes to trainer_v2.py.
"""
import sys

import dataset_duke as _dataset_duke
sys.modules["dataset"] = _dataset_duke

import model_50 as _m50
sys.modules["model"] = _m50

from config_dgx_duke_resnet50 import DGXConfigDukeResNet50
from trainer_v2 import run_stratified_cv

if __name__ == "__main__":
    cfg = DGXConfigDukeResNet50()
    run_stratified_cv(cfg)
