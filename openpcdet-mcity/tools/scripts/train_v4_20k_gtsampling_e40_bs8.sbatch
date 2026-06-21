#!/usr/bin/env bash
#SBATCH --job-name=pp_v4_20k_gt_e40_bs8
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=output/slurm_logs/%x-%j.out
#SBATCH --error=output/slurm_logs/%x-%j.err

set -euo pipefail
cd /users/PAS2119/integin1212/OpenPCDet_mcity_clean
mkdir -p output/slurm_logs
bash run_train_v4.sh
