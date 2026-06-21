#!/usr/bin/env bash
#SBATCH --job-name=pp_cotrain_v7
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=output/slurm_logs/%x-%j.out
#SBATCH --error=output/slurm_logs/%x-%j.err

set -euo pipefail

cd /users/PAS2119/integin1212/OpenPCDet_mcity_clean
mkdir -p output/slurm_logs

CFG="cfgs/custom_models/pointpillar_mcity_cotrain_v7_allclass.yaml"
EXTRA_TAG="cotrain_v7_allclass_50_25_25"
WANDB_PROJECT="openpcdet"

torchrun \
    --nproc_per_node=4 \
    --master_port=18888 \
    tools/train.py \
    --launcher pytorch \
    --cfg_file "${CFG}" \
    --workers 4 \
    --extra_tag "${EXTRA_TAG}" \
    --ckpt_save_interval 10 \
    --max_ckpt_save_num 10 \
    --use_wandb \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_name "${EXTRA_TAG}_$(date +%m%d_%H%M)"
