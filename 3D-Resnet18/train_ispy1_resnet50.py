"""Train 3D ResNet-50 on ISPY1 using DGX ISPY1 config.

Patches sys.modules so trainer_v2 uses model_50 instead of model,
requiring zero changes to trainer_v2.py.
"""
import sys
import model_50 as _m50

# Patch before trainer_v2 is imported so its top-level
# `from model import ResNet18Classifier, build_model` resolves here.
sys.modules["model"] = _m50

from config_dgx_ispy1_resnet50 import DGXConfigISPY1ResNet50 as Config  # noqa: E402
from trainer_v2 import run_stratified_cv                                  # noqa: E402

if __name__ == "__main__":
    cfg = Config()
    run_stratified_cv(cfg)
