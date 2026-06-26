#!/bin/bash
#SBATCH --job-name=cvt3d_test_s2_i1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=esplhpc-cp079,esplhpc-cp080,esplhpc-cp090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --output=/common/doutlab/Vision3D_models/Swin-Transformer/logs/cvt3d_test_%x_%j.out
#SBATCH --error=/common/doutlab/Vision3D_models/Swin-Transformer/logs/cvt3d_test_%x_%j.err

set -euo pipefail

ROOT="/common/doutlab/Vision3D_models"
WORKDIR="${ROOT}/Swin-Transformer"
mkdir -p "${WORKDIR}/logs"

module purge || true
module load cuda11.8/toolkit/11.8.0 || true
source /apps/anaconda3/2022.05/etc/profile.d/conda.sh
conda activate ml-gpu
unset PYTHONPATH

cd "${WORKDIR}"

echo "=== CvT3D Test Only: ISPY-2 checkpoints on ISPY-1 ==="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Date: $(date)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-not_set}"
echo

nvidia-smi
echo

PYTHONUNBUFFERED=1 python -u test_hpc_cvt3d.py \
  --checkpoint-dataset spy2 \
  --test-dataset spy1 \
  --batch-size 1 \
  --num-workers 2 \
  --force-tumor-crop \
  --device cuda