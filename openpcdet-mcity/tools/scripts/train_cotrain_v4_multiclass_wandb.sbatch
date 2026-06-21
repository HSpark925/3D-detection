#!/usr/bin/env bash
#SBATCH --job-name=pp_cotrain_v4_mc
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=output/slurm_logs/%x-%j.out
#SBATCH --error=output/slurm_logs/%x-%j.err

set -euo pipefail

cd /users/PAS2119/integin1212/OpenPCDet_mcity_clean
mkdir -p output/slurm_logs

PYTHON="/users/PAS2119/integin1212/miniconda3/envs/openpcdet/bin/python"
CFG="cfgs/custom_models/pointpillar_mcity_cotrain_v4_multiclass.yaml"
EXTRA_TAG="cotrain_v4_multiclass_75_17_8"
WANDB_PROJECT="mcity-barrels"

torchrun \
    --nproc_per_node=4 \
    --master_port=18888 \
    tools/train.py \
    --launcher pytorch \
    --cfg_file "${CFG}" \
    --workers 8 \
    --extra_tag "${EXTRA_TAG}" \
    --use_wandb \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_name "${EXTRA_TAG}_$(date +%m%d_%H%M)"
