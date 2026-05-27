#!/bin/bash
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --time=1-00:00:00
#SBATCH --job-name=swe-gym-build
#SBATCH --output=logs/sbatch_build_push_%j.log
#SBATCH --error=logs/sbatch_build_push_%j.log

set -euo pipefail

INSTANCE_IDS_FILE="${1:-swe_gym_instance_ids.txt}"
MAX_WORKERS="${2:-8}"
INSTANCE_NAME="$(basename "${INSTANCE_IDS_FILE}" .txt)"
STATE_FILE="build_push_state.${INSTANCE_NAME}.json"

WORKDIR="${WORKDIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "${WORKDIR}"
mkdir -p logs

# Hugging Face token for higher rate limits (set HF_TOKEN or use .env in repo root)
if [ -f .env ]; then
  set -a
  source .env
  set +a
fi
export HF_TOKEN="${HF_TOKEN:-}"

source .venv/bin/activate

echo "=== Job started at $(date) ==="
echo "Node: $(hostname)"
echo "Architecture: $(uname -m)"
echo "Docker version: $(docker --version)"
echo "Workers: ${MAX_WORKERS}"
echo "Instance IDs: ${INSTANCE_IDS_FILE}"
echo "State file: ${STATE_FILE}"
echo "==============================="

python scripts/batch_build_push.py \
    --dataset SWE-Gym/SWE-Gym \
    --split train \
    --instance_ids_file "${INSTANCE_IDS_FILE}" \
    --registry "${REGISTRY:-registry.example.com/namespace/swe-gym}" \
    --max_workers "${MAX_WORKERS}" \
    --push_env_images \
    --state_file "${STATE_FILE}"

echo "=== Job finished at $(date) ==="
