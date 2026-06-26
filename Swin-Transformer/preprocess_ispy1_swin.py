"""
Preprocess ISPY-1 NIfTI files -> .pt tensors for Swin-Transformer training.

Patches sys.modules so preprocess.py uses config_swin_ispy1.CFG
(DATASET=spy1, ISPY-1 paths) without modifying preprocess.py itself.
"""
import sys
import config_swin_ispy1 as _cfg_ispy1
sys.modules["config"] = _cfg_ispy1

from preprocess import main

if __name__ == "__main__":
    main()
