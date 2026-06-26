"""
Swin-Transformer configuration for ISPY-1.

Overrides DATASET, DATA_ROOT, WORK_DIR/OUTPUT_DIR/PREPROCESS_DIR from the
base ISPY-2 CFG. All hyperparameters (ROI_SIZE, FTV_THRESHOLD, model
architecture, LR, epochs) are inherited unchanged.

Docker volume mounts assumed:
  ~/Projects/3d-encoders           -> /workspace
  ~/Projects/ViT_BreastDCEDL       -> /data
"""
from config import CFG as _BaseCFG


class CFG(_BaseCFG):

    DATASET   = "spy1"
    DATA_ROOT = "/data/BreastDCEDL_ISPY1_min_crop/BreastDCEDL_ISPY1_min_crop"

    # Keep same shared metadata CSV — filtered by DATASET = "spy1" in preprocess.py
    METADATA_CSV = "/data/BreastDCEDL_metadata_min_crop.csv"

    # Separate output directories so ISPY-2 results are not overwritten
    WORK_DIR       = "/workspace/pipeline_ispy1"
    OUTPUT_DIR     = f"{WORK_DIR}/swin_pcr_outputs"
    PREPROCESS_DIR = f"{WORK_DIR}/swin_pcr_preprocessed"
