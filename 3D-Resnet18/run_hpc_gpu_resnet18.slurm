#!/bin/bash
#SBATCH --job-name=resnet18_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=esplhpc-cp080,esplhpc-cp090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=3-00:00:00
#SBATCH --output=/common/doutlab/Vision3D_models/3D-ResNet18/logs/resnet18_%x_%j.out
#SBATCH --error=/common/doutlab/Vision3D_models/3D-ResNet18/logs/resnet18_%x_%j.err

set -euo pipefail

DATASET="${1:?Usage: sbatch run_hpc_gpu_resnet18.slurm ispy1|ispy2|duke}"
ROOT="/common/doutlab/Vision3D_models"
WORKDIR="${ROOT}/3D-ResNet18"
PROFILE_ISPY1_GN="${WORKDIR}/shared_training_profile_ispy1_resnet18_gn_bs4.json"
PROFILE_ISPY2_GN="${WORKDIR}/shared_training_profile_ispy2_resnet18_gn_bs4.json"
PROFILE_DUKE_GN="${WORKDIR}/shared_training_profile_duke_resnet18_gn_bs4.json"

mkdir -p "${WORKDIR}/logs"

echo "=== 3D ResNet18 GPU Training ==="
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

cd "${WORKDIR}"

if [ "${DATASET}" = "ispy1" ] && [ -f "${PROFILE_ISPY1_GN}" ]; then
    export TRAINING_PROFILE_PATH="${PROFILE_ISPY1_GN}"
    echo "Using training profile override: ${TRAINING_PROFILE_PATH}"
elif [ "${DATASET}" = "ispy2" ] && [ -f "${PROFILE_ISPY2_GN}" ]; then
    export TRAINING_PROFILE_PATH="${PROFILE_ISPY2_GN}"
    echo "Using training profile override: ${TRAINING_PROFILE_PATH}"
elif [ "${DATASET}" = "duke" ] && [ -f "${PROFILE_DUKE_GN}" ]; then
    export TRAINING_PROFILE_PATH="${PROFILE_DUKE_GN}"
    echo "Using training profile override: ${TRAINING_PROFILE_PATH}"
else
    echo "Using default shared training profile discovery"
fi

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:128"
echo "PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF}"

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
print(f"torch {torch.__version__}  arch_list={arch_list}  cc70_present={cc70}")
if not cc70:
    print("Reinstalling torch==2.3.1+cu118 torchvision==0.18.1+cu118 from the cu118 index...")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "--quiet",
        "torch==2.3.1+cu118", "torchvision==0.18.1+cu118",
        "--index-url", "https://download.pytorch.org/whl/cu118",
    ])
    print("Reinstall complete.")
PY
python - <<'PY'
import torch
if torch.cuda.is_available():
    arch_list = torch.cuda.get_arch_list()
    print(f"torch (post-fix): {torch.__version__}  arch_list={arch_list}")
    assert any(a.startswith("7.0") for a in arch_list), (
        f"V100 (CC 7.0) is not in this torch's arch_list: {arch_list}. "
        "Aborting job; the ml-gpu env has an unsupported torch build."
    )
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
PYTHONUNBUFFERED=1 python -u train_hpc_gpu.py --dataset "${DATASET}"

echo "=== Done: $(date) ==="
