#!/usr/bin/env bash
#SBATCH --job-name=infer_ouster_may
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=output/slurm_logs/%x-%j.out
#SBATCH --error=output/slurm_logs/%x-%j.err

set -euo pipefail

cd /users/PAS2119/integin1212/OpenPCDet_mcity_clean

PYTHON=/users/PAS2119/integin1212/miniconda3/envs/openpcdet/bin/python
CFG=tools/cfgs/custom_models/pointpillar_mcity_ouster_may_05_20_test.yaml
CKPT=output/users/PAS2119/integin1212/OpenPCDet_mcity_clean/tools/cfgs/custom_models/pointpillar_mcity_anchor_v3_first_mid_17k_train20p_seed42/train20p_seed42_e80_bs2_wandb/ckpt/checkpoint_epoch_80.pth
OUT_DIR=output/predictions/pp_firstmid17k_train20p_seed42_e80_bs2/ouster_may_05_20
LOCAL_LABEL_DIR=data/mcity_ouster_may_05_20/pred_labels/pp_firstmid17k_train20p_seed42_e80_bs2_ouster_may_05_20

mkdir -p output/slurm_logs

"${PYTHON}" -u tools/infer_custom.py \
  --cfg_file "${CFG}" \
  --ckpt "${CKPT}" \
  --output_dir "${OUT_DIR}" \
  --batch_size 2 \
  --workers 4 \
  --score_thresh 0.0

mkdir -p "${LOCAL_LABEL_DIR}"
cp -a "${OUT_DIR}/txt/." "${LOCAL_LABEL_DIR}/"

echo "Prediction txt copied to ${LOCAL_LABEL_DIR}"
