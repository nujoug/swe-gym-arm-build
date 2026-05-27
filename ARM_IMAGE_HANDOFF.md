# SWE-Gym ARM Image Handoff

This repo contains the SWE-Gym ARM64 image build changes and helper scripts.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -U pip
python3 -m pip install -e .
```

## Build

```bash
export REGISTRY=registry.example.com/namespace/swe-gym

python scripts/batch_build_push.py \
  --dataset SWE-Gym/SWE-Gym \
  --split train \
  --instance_ids_file swe_gym_instance_ids.txt \
  --registry "${REGISTRY}" \
  --max_workers 8 \
  --push_env_images \
  --state_file build_push_state.swe_gym_instance_ids.json
```

For Slurm:

```bash
REGISTRY=registry.example.com/namespace/swe-gym sbatch scripts/sbatch_build_push.sh swe_gym_instance_ids.txt 8
```

Failed-instance lists are under `handoff/failed_instances/`.
