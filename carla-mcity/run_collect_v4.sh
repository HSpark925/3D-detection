#!/usr/bin/env bash
# =============================================================================
# run_collect_v4.sh  —  CARLA 데이터 수집
#
# LiDAR : 64ch / 1,300,000 pps / range=50m  (Ouster OS1-64 근사)
# 라벨  : max-distance=35m  (0-18m:≥30pts, 18-35m:≥15pts)
# ego   : static, x=140 y=-5  (18m내 배럴 36개 최적 위치)
# =============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
OPENPCDET_DIR="/users/PAS2119/integin1212/OpenPCDet_mcity_clean"

DATASET_DIR="${ROOT_DIR}/dataset_mcity_v4_20k"
BARREL_CSV="${ROOT_DIR}/data_collection/mcity_anchor_barrels_v3.csv"
CARLA_EGG="${ROOT_DIR}/CARLA_0.9.12/PythonAPI/carla/dist/carla-0.9.12-py3.7-linux-x86_64.egg"
CARLA_PYTHON="/users/PAS2119/integin1212/miniconda3/envs/carla0912/bin/python"

MAP_NAME="McityMap_Main"
FRAMES=20000
SEED=42

# ego: x=140, y=-5, z=auto(road snap), roll=0, pitch=0, yaw=0
EGO_TRANSFORM="140,-5,0,0,0,0"

echo "============================================================"
echo "  CARLA 데이터 수집 v4"
echo "  LiDAR : 64ch / 1.3M pps / range=50m → ~65,000 pts/frame"
echo "  라벨  : max-distance=35m"
echo "  ego   : static at (140, -5)  →  18m내 배럴 36개"
echo "  출력  : ${DATASET_DIR}"
echo "  프레임: ${FRAMES}"
echo "============================================================"

mkdir -p "${DATASET_DIR}"

PYTHONPATH="${CARLA_EGG}:${PYTHONPATH:-}" "${CARLA_PYTHON}" \
  "${ROOT_DIR}/data_collection/collect_mcity_bbox_bin_20k.py" \
  --map "${MAP_NAME}" \
  --out "${DATASET_DIR}" \
  --frames "${FRAMES}" \
  --seed "${SEED}" \
  --cars 15 \
  --pedestrians 10 \
  --barrels 0 \
  --barrel-csv "${BARREL_CSV}" \
  --barrel-bbox "1.20,0.80,0.80" \
  --label-filters "Car=vehicle.*;Pedestrian=walker.pedestrian.*;Barrel=static.prop.barrel" \
  --max-distance 35 \
  --static-ego \
  --manual-ego-transform "${EGO_TRANSFORM}" \
  --prefer-manual-ego-transform \
  --require-barrel \
  --min-valid-barrels 1 \
  --preferred-valid-barrels 3 \
  --drop-empty-visible \
  --lidar-z 2.2 \
  --no-rendering \
  --progress-interval 100

echo ""
FRAME_COUNT=$(ls "${DATASET_DIR}/velodyne/"*.bin 2>/dev/null | wc -l)
echo "[완료] velodyne: ${FRAME_COUNT} 프레임"

# 검증
"${CARLA_PYTHON}" - << PYEOF
import os, random
label_dir = "${DATASET_DIR}/labels"
if not os.path.isdir(label_dir):
    import sys; sys.exit(0)
files = sorted(os.listdir(label_dir))
random.seed(42)
sample = random.sample(files, min(200, len(files)))
counts, barrel_frames = {}, 0
for f in sample:
    has_b = False
    with open(os.path.join(label_dir, f)) as fp:
        for line in fp:
            p = line.strip().split()
            if len(p) == 8:
                counts[p[0]] = counts.get(p[0], 0) + 1
                if p[0] == 'Barrel': has_b = True
    if has_b: barrel_frames += 1
n = len(sample)
print(f"  샘플 {n}프레임:")
for cls, cnt in sorted(counts.items()):
    print(f"    {cls}: {cnt}개  ({cnt/n:.1f}/frame)")
print(f"  배럴 포함: {barrel_frames}/{n} ({barrel_frames/n*100:.0f}%)")
PYEOF

echo ""
echo "다음: cd ${OPENPCDET_DIR} && bash run_prepare_v4.sh"
