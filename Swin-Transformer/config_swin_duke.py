"""
Swin-Transformer configuration for Duke dataset.

Overrides DATASET, DATA_ROOT, WORK_DIR/OUTPUT_DIR/PREPROCESS_DIR from the
base ISPY-2 CFG. Adds Duke-specific paths for MAMA-MIA masks and metadata.

Duke differs from ISPY:
  1. DCE filename: {pid}_duke_dce_aqc_{idx}.nii.gz  (no 'vis1' segment)
  2. DCE directory: crop_min_dce/  (not dce/)
  3. Masks: MAMA-MIA full-volume segmentations (separate directory)
  4. Loading: raw nib.load (no canonical reorientation)
  5. Two metadata CSVs required (min-crop + original Duke)

Docker volume mounts assumed:
  ~/Projects/3d-encoders           -> /workspace
  ~/Projects/ViT_BreastDCEDL       -> /data
"""
from config import CFG as _BaseCFG


class CFG(_BaseCFG):

    DATASET   = "duke"
    DATA_ROOT = "/data/BreastDCEDL_DUKE_min_crop/BreastDCEDL_DUKE_min_crop"

    METADATA_CSV      = "/data/BreastDCEDL_metadata_min_crop.csv"
    DUKE_METADATA_CSV = "/workspace/BreastDCEDL_duke_metadata.csv"
    MASK_DIR          = "/data/MAMA_MIA_ALL_Tumor_Segmentations"

    WORK_DIR       = "/workspace/pipeline_duke"
    OUTPUT_DIR     = f"{WORK_DIR}/swin_pcr_outputs"
    PREPROCESS_DIR = f"{WORK_DIR}/swin_pcr_preprocessed"
