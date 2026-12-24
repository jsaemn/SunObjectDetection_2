#!/bin/bash
#SBATCH --partition=debug
#SBATCH --qos=student-node2
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=3
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --job-name=coronal-ch3
#SBATCH --output=slurm-%j.log

set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS=1
export MPLBACKEND=Agg
export CUBLAS_WORKSPACE_CONFIG=:4096:8

/opt/lab/envs/teaching-2026e/bin/python -u -m checkpoint3.benchmark \
  --data "${CH3_DATA:?Set CH3_DATA to the prepared NPZ}" \
  --out "${CH3_OUT:?Set CH3_OUT to the result directory}" \
  --device cuda --threads "$SLURM_CPUS_PER_TASK" --epochs "${CH3_EPOCHS:-24}"
