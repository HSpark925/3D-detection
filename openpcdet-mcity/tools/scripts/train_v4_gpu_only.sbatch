#!/usr/bin/env bash
#SBATCH --job-name=pp_v4_20k_gt_e40_bs8
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/users/PAS2119/integin1212/OpenPCDet_mcity_clean/output/slurm_logs/%x-%j.out
#SBATCH --error=/users/PAS2119/integin1212/OpenPCDet_mcity_clean/output/slurm_logs/%x-%j.err

# ============================================================
# train_v4_gpu_only.sbatch
# run_prepare_v4.sh 완료 후 GPU 학습만 제출할 때 사용
# ============================================================
set -euo pipefail

ROOT="/users/PAS2119/integin1212/OpenPCDet_mcity_clean"
PYTHON="/users/PAS2119/integin1212/miniconda3/envs/openpcdet/bin/python"
OPENPCDET_DATA="${ROOT}/data/custom_v4_20k"
MODEL_CFG="cfgs/custom_models/pointpillar_mcity_v4_train100p_gtsampling_e40_bs8.yaml"
EXTRA_TAG="v4_20k_gtsampling_e40_bs8"

mkdir -p "${ROOT}/output/slurm_logs"

# ── 전제 조건 확인 ──────────────────────────────────────────
echo "=== GPU 학습 전제 조건 확인 ==="
TRAIN_PKL="${OPENPCDET_DATA}/custom_infos_train.pkl"
DB_PKL="${OPENPCDET_DATA}/custom_dbinfos_train.pkl"
if [[ ! -f "${TRAIN_PKL}" ]]; then
    echo "❌ pkl 없음: ${TRAIN_PKL}"
    echo "   먼저 run_prepare_v4.sh 실행 필요"
    exit 1
fi
if [[ ! -f "${DB_PKL}" ]]; then
    echo "❌ dbinfos pkl 없음: ${DB_PKL}"
    echo "   먼저 run_prepare_v4.sh 실행 필요"
    exit 1
fi

TRAIN_N=$(wc -l < "${OPENPCDET_DATA}/ImageSets/train.txt")
echo "✅ train: ${TRAIN_N}프레임"
echo "✅ pkl 존재: custom_infos_train.pkl, custom_dbinfos_train.pkl"

python3 - << PYEOF
import pickle
with open("${DB_PKL}", "rb") as f:
    db = pickle.load(f)
for cls, entries in db.items():
    print(f"  DB {cls}: {len(entries)}개")
PYEOF

echo ""
echo "=== 학습 시작 ==="
echo "  config: ${MODEL_CFG}"
echo "  tag:    ${EXTRA_TAG}"
echo "  epochs: 40  batch: 8  workers: 8"
echo ""

cd "${ROOT}/tools"
"${PYTHON}" train.py \
    --cfg_file "${MODEL_CFG}" \
    --workers 8 \
    --extra_tag "${EXTRA_TAG}"

echo ""
echo "============================================================"
echo "  학습 완료!"
find "${ROOT}/output" -name "checkpoint_epoch_40.pth" 2>/dev/null | tail -1
echo "============================================================"
