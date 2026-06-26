"""
Train Swin-Transformer on Duke using 5-fold stratified CV.

Patches sys.modules so train_v2.py uses config_swin_duke.CFG
(DATASET=duke, Duke paths, separate output dir) without any
changes to train_v2.py, model.py, or dataset.py.
"""
import sys
import config_swin_duke as _cfg_duke
sys.modules["config"] = _cfg_duke

from train_v2 import main

if __name__ == "__main__":
    main()
