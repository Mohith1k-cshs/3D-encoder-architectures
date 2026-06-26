#!/bin/bash
#SBATCH --job-name=segresnetds2_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=esplhpc-cp080,esplhpc-cp090,esplhpc-cp079
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=3-00:00:00
#SBATCH --output=/common/doutlab/Vision3D_models/3D-SegResNetDS2/logs/segresnetds2_%x_%j.out
#SBATCH --error=/common/doutlab/Vision3D_models/3D-SegResNetDS2/logs/segresnetds2_%x_%j.err

set -euo pipefail

DATASET="${1:?Usage: sbatch run_hpc_gpu_segresnetds2.slurm ispy1|ispy2|duke}"
ROOT="/common/doutlab/Vision3D_models"
WORKDIR="${ROOT}/3D-SegResNetDS2"

mkdir -p "${WORKDIR}/logs"

echo "=== 3D SegResNetDS2 GPU Training ==="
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

echo "=== Ensuring PyTorch supports V100 (CC 7.0) ==="
# V100 nodes (compute capability 7.0) require a torch wheel built with CC 7.0.
# PyTorch 2.4+ dropped CC 7.0 from prebuilt wheels, so the ml-gpu env can be missing it
# and cuDNN then fails on the first 3D conv with:
#   RuntimeError: GET was unable to find an engine to execute this computation
# If 7.0 is missing, reinstall torch 2.3.1+cu118 (last release with V100 in prebuilt wheels).
python - <<'PY'
import subprocess, sys, torch
if not torch.cuda.is_available():
    print("No CUDA device visible; skipping CC 7.0 preflight.")
    raise SystemExit(0)
arch_list = torch.cuda.get_arch_list()
cc70 = any(a.startswith("7.0") for a in arch_list)
print(f"torch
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
PYTHONUNBUFFERED=1 python -u train_hpc_gpu_segresnetds2.py --dataset "${DATASET}"

echo "=== Done: $(date) ==="
