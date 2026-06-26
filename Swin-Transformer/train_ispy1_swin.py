"""
Train Swin-Transformer on ISPY-1 using 5-fold stratified CV.

Patches sys.modules so train_v2.py uses config_swin_ispy1.CFG
(DATASET=spy1, ISPY-1 paths, separate output dir) without any
changes to train_v2.py, model.py, or dataset.py.
"""
import sys
import config_swin_ispy1 as _cfg_ispy1
sys.modules["config"] = _cfg_ispy1

from train_v2 import main

if __name__ == "__main__":
    main()
