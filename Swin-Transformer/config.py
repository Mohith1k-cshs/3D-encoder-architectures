"""
Configuration for 3D Swin Transformer pCR prediction pipeline.

References:
  [1] Liu et al., "Swin Transformer: Hierarchical Vision Transformer
      using Shifted Windows," ICCV 2021, arXiv:2103.14030
  [2] Hatamizadeh et al., "Swin UNETR," MICCAI 2021, arXiv:2201.01266
  [3] Comes et al., Cancer Medicine 13(24), e70482, 2024
"""


class CFG:
    # ── Dataset ───────────────────────────────────────────────────────
    DATASET          = "spy2"               # "spy1" or "spy2"

    # ── Paths (inside Docker container) ──────────────────────────────
    DATA_ROOT        = "/data/BreastDCEDL_ISPY2_min_crop/BreastDCEDL_ISPY2_min_crop"
    METADATA_CSV     = "/data/BreastDCEDL_metadata_min_crop.csv"
    WORK_DIR         = "/workspace/pipeline"
    OUTPUT_DIR       = f"{WORK_DIR}/swin_pcr_outputs"
    PREPROCESS_DIR   = f"{WORK_DIR}/swin_pcr_preprocessed"

    # ── Input channels (DCE) ─────────────────────────────────────────
    MAP_NAMES       = ["pre", "early_post", "late_post", "ftv_mask"]
    IN_CHANNELS     = 4                     # pre, early post, late post, FTV mask
    FTV_THRESHOLD   = 70.0                  # min % early enhancement for FTV mask
    ROI_SIZE        = (32, 64, 64)          # (D, H, W) tumor-centered crop at TARGET_SPACING
    TARGET_SPACING  = (1.0, 1.0, 1.0)      # isotropic resampling

    # ── Swin-Tiny-3D encoder  [1,2] ──────────────────────────────────
    PATCH_SIZE      = 2
    EMBED_DIM       = 48                    # C; divisible by num_heads[0]
    DEPTHS          = (2, 2, 2, 2)          # blocks per stage
    NUM_HEADS       = (3, 6, 12, 24)        # heads per stage
    WINDOW_SIZE     = (7, 7, 7)
    MLP_RATIO       = 4.0
    DROP_RATE       = 0.1
    ATTN_DROP_RATE  = 0.1
    DROP_PATH_RATE  = 0.2                   # stochastic depth

    # ── Pre-trained weights (MONAI SSL on 5050 CT scans)  [2] ──────
    USE_PRETRAINED  = True
    PRETRAINED_URL  = ("https://github.com/Project-MONAI/"
                       "MONAI-extra-test-data/releases/download/"
                       "0.8.1/ssl_pretrained_weights.pth")
    USE_CHECKPOINT  = True                  # gradient checkpointing

    # ── Training ──────────────────────────────────────────────────────
    SEED            = 42
    N_FOLDS         = 5
    BATCH_SIZE      = 4
    NUM_WORKERS     = 2
    WEIGHT_DECAY    = 1e-3
    PATIENCE        = 10                    # early stopping patience

    # Phase 1: supervised contrastive pre-training  (v1 only)
    P1_EPOCHS       = 40
    P1_LR           = 1e-3
    P1_TEMP         = 0.1                   # SupCon temperature

    # Phase 2: frozen encoder, linear probe  [3]  (v1 only)
    P2_EPOCHS       = 30
    P2_LR           = 1e-2

    # Phase 3: end-to-end fine-tune  (v1 only)
    P3_EPOCHS       = 25
    P3_LR           = 1e-4
    P3_SUPCON_WEIGHT = 0.1                  # auxiliary SupCon loss weight

    # ── v2 Training: unified single-phase end-to-end ─────────
    EPOCHS          = 100
    LEARNING_RATE   = 1e-4

    # Focal loss  [3]  γ=2, α from class frequency
    FOCAL_GAMMA     = 2.0

    # ── Augmentation ──────────────────────────────────────────────────
    AUG = {
        "flip_prob":       0.5,
        "rot90_prob":      0.5,
        "scale_range":     (0.9, 1.1),
        "shift_range":     (-0.1, 0.1),
        "noise_std":       0.03,
        "cutout_prob":     0.3,
        "cutout_size":     (16, 16, 8),
    }

    # ── Evaluation ────────────────────────────────────────────────────
    N_BOOT          = 2000
    N_PERM          = 2000
