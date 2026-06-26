#!/bin/bash
#SBATCH --job-name=convnextv2_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
# Keep this workload off the newer mixed GPU nodes where ConvNeXtV2 depthwise
# Conv3d repeatedly hit illegal-memory-access failures with the shared torch build.
#SBATCH --exclude=esplhpc-cp080,esplhpc-cp081,esplhpc-cp087,esplhpc-cp088,esplhpc-cp090,esplhpc-cp097
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=3-00:00:00
#SBATCH --output=/common/doutlab/Vision3D_models/ConvNeXtV2/logs/convnextv2_%x_%j.out
#SBATCH --error=/common/doutlab/Vision3D_models/ConvNeXtV2/logs/convnextv2_%x_%j.err

set -euo pipefail

DATASET="${1:?Usage: sbatch run_hpc_gpu_convnextv2.slurm ispy1|ispy2|duke}"
ROOT="/common/doutlab/Vision3D_models"
WORKDIR="${ROOT}/ConvNeXtV2"

case "${DATASET}" in
  ispy1)
    DATASET_NAME="spy1"
    CACHE_DIR="${ROOT}/preprocessed/ispy1"
    OUT_DIR="${WORKDIR}/outputs_hpc_gpu_ispy1"
    BATCH_SIZE=1
    ;;
  ispy2)
    DATASET_NAME="spy2"
    CACHE_DIR="${ROOT}/preprocessed/ispy2"
    OUT_DIR="${WORKDIR}/outputs_hpc_gpu_ispy2"
    BATCH_SIZE=1
    ;;
  duke)
    DATASET_NAME="duke"
    CACHE_DIR="${ROOT}/preprocessed/duke"
    OUT_DIR="${WORKDIR}/outputs_hpc_gpu_duke"
    BATCH_SIZE=1
    ;;
  *)
    echo "Unsupported dataset: ${DATASET} (expected ispy1|ispy2|duke)"
    exit 1
    ;;
esac

CLINICAL_CSV="${ROOT}/BreastDCEDL-main/BreastDCEDL_metadata_min_crop.csv"

mkdir -p "${WORKDIR}/logs" "${OUT_DIR}"

echo "=== ConvNeXtV2 3D GPU Training ==="
echo "Dataset arg: ${DATASET}"
echo "Mapped dataset_name: ${DATASET_NAME}"
echo "Cache dir: ${CACHE_DIR}"
echo "Clinical CSV: ${CLINICAL_CSV}"
echo "Output dir: ${OUT_DIR}"
echo "Batch size: ${BATCH_SIZE}"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Date: $(date)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-not_set}"
echo

if [ ! -d "${CACHE_DIR}" ]; then
  echo "ERROR: cache dir not found: ${CACHE_DIR}"
  exit 1
fi

if [ ! -f "${CLINICAL_CSV}" ]; then
  echo "ERROR: clinical CSV not found: ${CLINICAL_CSV}"
  exit 1
fi

N_CACHE=$(find "${CACHE_DIR}" -maxdepth 1 -name '*.pt' | wc -l | tr -d ' ')
echo "Cached .pt files: ${N_CACHE}"
if [ "${N_CACHE}" -eq 0 ]; then
  echo "ERROR: no .pt cache files found in ${CACHE_DIR}"
  exit 1
fi
echo

module purge || true
module load cuda11.8/toolkit/11.8.0 || true
# Source conda init only — do NOT load anaconda3 module as it leaks Python 3.9
# site-packages into PYTHONPATH and breaks numpy in the ml-gpu (Python 3.10) env.
source /apps/anaconda3/2022.05/etc/profile.d/conda.sh
conda activate ml-gpu
# Clear any PYTHONPATH inherited from the scheduler or module system so only
# the activated conda env's site-packages are on the path.
unset PYTHONPATH

cd "${WORKDIR}"

export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128"
echo "PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF}"
export CUDA_LAUNCH_BLOCKING=1
echo "CUDA_LAUNCH_BLOCKING=${CUDA_LAUNCH_BLOCKING}"
echo

echo "=== GPU ==="
nvidia-smi
echo

# ---------------------------------------------------------------------------
# PyTorch guard (ResNet18-style): V100 nodes require a wheel with sm_70.
# If missing, reinstall torch 2.3.1+cu118 (last prebuilt wheel line with sm_70).
# ---------------------------------------------------------------------------
echo "=== Verifying PyTorch / GPU compatibility ==="
python - <<'PY'
import subprocess, sys, torch
if not torch.cuda.is_available():
  print("No CUDA device visible; skipping CC 7.0 preflight.")
  raise SystemExit(0)
arch_list = torch.cuda.get_arch_list()
cc70 = any("70" in a for a in arch_list)
print(f"torch {torch.__version__}  arch_list={arch_list}  cc70_present={cc70}")
if not cc70:
  print("Reinstalling torch==2.3.1+cu118 torchvision==0.18.1+cu118 from the cu118 index...")
  subprocess.check_call([
    sys.executable, "-m", "pip", "install", "--quiet", "--no-compile",
    "torch==2.3.1+cu118", "torchvision==0.18.1+cu118",
    "--index-url", "https://download.pytorch.org/whl/cu118",
  ])
  print("Reinstall complete.")
  arch_list = torch.cuda.get_arch_list()
  print(f"torch (post-fix): {torch.__version__}  arch_list={arch_list}")
  assert any("70" in a for a in arch_list), (
    f"V100 (CC 7.0) is not in this torch's arch_list: {arch_list}. "
    "Aborting job; the ml-gpu env has an unsupported torch build."
  )
PY
echo

echo "=== Python environment ==="
which python
python --version
python - <<'PY'
import torch
print("torch", torch.__version__)
print("torch_cuda", torch.version.cuda)
print("cuda", torch.cuda.is_available())
print("device_count", torch.cuda.device_count())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
    print("device_cc", torch.cuda.get_device_capability(0))
PY
echo

echo "=== Python dependencies ==="
python -m pip install --quiet --no-compile timm nibabel pandas scikit-learn matplotlib scipy
python -m pip check 2>&1 | grep -v "^No broken" || true

python - <<'PY'
import timm, nibabel, pandas, sklearn, scipy, torch
print("timm", timm.__version__)
print("nibabel", nibabel.__version__)
print("pandas", pandas.__version__)
print("sklearn", sklearn.__version__)
print("scipy", scipy.__version__)
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
PY
echo

echo "=== Starting training ==="
PYTHONUNBUFFERED=1 python -u main_pretrain.py \
  --data_mode flat_cache \
  --cache_dir "${CACHE_DIR}" \
  --clinical_csv "${CLINICAL_CSV}" \
  --dataset_name "${DATASET_NAME}" \
  --num_folds 5 \
  --in_chans 4 \
  --num_classes 2 \
  --model convnextv2_atto \
  --batch_size "${BATCH_SIZE}" \
  --epochs 1000 \
  --patience 50 \
  --num_workers 2 \
  --device cuda \
  --flat_cache_apply_crop_pad false \
  --enable_zscore false \
  --normalize_dce_only true \
  --output_dir "${OUT_DIR}"

echo "=== Done: $(date) ==="
