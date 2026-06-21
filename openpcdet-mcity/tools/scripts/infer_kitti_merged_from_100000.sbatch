#!/usr/bin/env bash
#SBATCH --job-name=infer_km_100000
#SBATCH --account=PAS2119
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
CFG=tools/cfgs/custom_models/pointpillar_mcity_anchor_v3_first_mid_17k_train20p_seed42_train_infer.yaml
CKPT=output/users/PAS2119/integin1212/OpenPCDet_mcity_clean/tools/cfgs/custom_models/pointpillar_mcity_anchor_v3_first_mid_17k_train20p_seed42/train20p_seed42_e80_bs2_wandb/ckpt/checkpoint_epoch_80.pth
DATA_PATH=local_inference_check/kitti_merged_from_100000/velodyne
OUT_DIR=local_inference_check/kitti_merged_from_100000/predictions
LOCAL_LABEL_DIR=local_inference_check/kitti_merged_from_100000/pred_labels

mkdir -p output/slurm_logs

"${PYTHON}" -u tools/infer_custom.py \
  --cfg_file "${CFG}" \
  --ckpt "${CKPT}" \
  --output_dir "${OUT_DIR}" \
  --data_path "${DATA_PATH}" \
  --start_frame_id 100000 \
  --batch_size 2 \
  --workers 4 \
  --score_thresh 0.0

mkdir -p "${LOCAL_LABEL_DIR}"
cp -a "${OUT_DIR}/txt/." "${LOCAL_LABEL_DIR}/"

echo "Saved predictions to ${OUT_DIR}"
echo "Prediction txt copied to ${LOCAL_LABEL_DIR}"
