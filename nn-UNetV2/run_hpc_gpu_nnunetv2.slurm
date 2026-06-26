#!/bin/bash
#SBATCH --job-name=nnunetv2_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=esplhpc-cp080,esplhpc-cp090,esplhpc-cp079
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=3-00:00:00
#SBATCH --output=/common/doutlab/Vision3D_models/nn-UNetV2/logs/nnunetv2_%x_%j.out
#SBATCH --error=/common/doutlab/Vision3D_models/nn-UNetV2/logs/nnunetv2_%x_%j.err

set -euo pipefail

DATASET="${1:?Usage: sbatch run_hpc_gpu_nnunetv2.slurm ispy1|ispy2|duke}"
ROOT="/common/doutlab/Vision3D_models"
WORKDIR="${ROOT}/nn-UNetV2"

mkdir -p "${WORKDIR}/logs"

echo "=== nn-UNetV2 Classification GPU Training ==="
echo "Dataset: ${DATASET}"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Date: $(date)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-not_set}"
echo

module purge || true
module load cuda11.8/toolkit/11.8.0 || true
source /apps/anaconda3/2022.05/etc/profile.d/conda.sh
conda activate ml-gpu

# Reduce allocator fragmentation for large 3D training tensors.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "${WORKDIR}"

echo "=== GPU ==="
nvidia-smi
echo

echo "=== Python environment ==="
which python
python --version
python - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda", torch.cuda.is_available())
print("device_count", torch.cuda.device_count())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
PY
echo

echo "=== Installing/verifying Python dependencies ==="
python -m pip install --quiet --upgrade nibabel pandas scikit-learn monai matplotlib scipy
python - <<'PY'
import monai, nibabel, pandas, sklearn, scipy, torch
print("monai", monai.__version__)
print("nibabel", nibabel.__version__)
print("pandas", pandas.__version__)
print("sklearn", sklearn.__version__)
print("scipy", scipy.__version__)
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
PY
echo

echo "=== Starting training ==="
PYTHONUNBUFFERED=1 python -u train_hpc_gpu_nnunetv2.py --dataset "${DATASET}"

echo "=== Done: $(date) ==="
