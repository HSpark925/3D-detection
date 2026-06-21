#!/usr/bin/env bash
#SBATCH --job-name=train_v4_clean_4gpu
#SBATCH --account=PAS2119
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

PYTHON=/users/PAS2119/integin1212/miniconda3/envs/openpcdet/bin/python
CFG=tools/cfgs/custom_models/pointpillar_mcity_anchor_v4_clean_20k_e80_bs8.yaml
NUM_GPUS=4

echo "[학습] 4-GPU DDP 시작 (batch_size=8 per GPU, total=32)"
torchrun \
    --nproc_per_node=${NUM_GPUS} \
    --master_port=18888 \
    tools/train.py \
    --launcher      pytorch \
    --cfg_file      "${CFG}" \
    --batch_size    8 \
    --epochs        80 \
    --extra_tag     v4_clean_20k_e80_bs8_4gpu \
    --workers       4 \
    --use_wandb \
    --wandb_project openpcdet_mcity \
    --wandb_name    v4_clean_20k_e80_bs8_4gpu

echo "[완료]"
