#!/usr/bin/env bash
#SBATCH --job-name=prep_train_v4_clean
#SBATCH --account=PAS2119
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=output/slurm_logs/%x-%j.out
#SBATCH --error=output/slurm_logs/%x-%j.err

set -euo pipefail
cd /users/PAS2119/integin1212/OpenPCDet_mcity_clean
mkdir -p output/slurm_logs

PYTHON=/users/PAS2119/integin1212/miniconda3/envs/openpcdet/bin/python
RAW_DATA=/users/PAS2119/integin1212/carla_mcity/dataset_v4_clean_20k
OPENPCDET_DATA=data/custom_v4_clean_20k
CFG=tools/cfgs/custom_models/pointpillar_mcity_anchor_v4_clean_20k_e80_bs8.yaml

# ── 전제 조건 확인 ────────────────────────────────────────────────
FRAME_COUNT=$(ls "${RAW_DATA}/velodyne/"*.bin 2>/dev/null | wc -l || echo 0)
if [[ "${FRAME_COUNT}" -eq 0 ]]; then
    echo "ERROR: 수집된 데이터 없음 → ${RAW_DATA}/velodyne/"
    echo "먼저 collect_v4_clean.sh 를 CARLA 머신에서 실행하세요."
    exit 1
fi
echo "[OK] 수집 프레임: ${FRAME_COUNT}"

# ── Step 1: symlink ───────────────────────────────────────────────
if [ ! -e "${OPENPCDET_DATA}" ]; then
    ln -s "$(realpath "${RAW_DATA}")" "${OPENPCDET_DATA}"
    echo "[OK] symlink: ${OPENPCDET_DATA} -> ${RAW_DATA}"
else
    echo "[OK] symlink already exists: ${OPENPCDET_DATA}"
fi

# ── Step 2: GT label 크기 검증 ───────────────────────────────────
echo ""
echo "[Step 2] barrel label 검증..."
"${PYTHON}" - << 'PYEOF'
import os, pathlib, sys
label_dir = pathlib.Path("data/custom_v4_clean_20k/labels")
if not label_dir.exists():
    print("  ERROR: labels 디렉토리 없음"); sys.exit(1)
files = sorted(label_dir.glob("*.txt"))[:500]
barrel_h, barrel_z = [], []
for f in files:
    for line in f.read_text().splitlines():
        p = line.split()
        if len(p) == 8 and p[0] == 'Barrel':
            barrel_h.append(float(p[1]))
            barrel_z.append(float(p[6]))
if not barrel_h:
    print("  WARNING: 샘플에 배럴 라벨 없음")
else:
    print(f"  barrel h avg={sum(barrel_h)/len(barrel_h):.3f} (기대: 1.200)")
    print(f"  barrel z avg={sum(barrel_z)/len(barrel_z):.3f} (기대: -1.41)")
    ok_h = all(abs(h - 1.20) < 0.01 for h in barrel_h)
    ok_z = abs(sum(barrel_z)/len(barrel_z) - (-1.41)) < 0.1
    if not ok_h: print("  ERROR: barrel 크기 불일치"); sys.exit(1)
    if not ok_z: print("  WARNING: barrel z 불일치 — z_offset 재확인 필요")
    print("  OK")
PYEOF

# ── Step 3: infos + gt_database 생성 ─────────────────────────────
echo ""
echo "[Step 3] custom infos + gt_database 생성..."
"${PYTHON}" tools/process_tools/create_custom_infos_from_cfg.py \
    --cfg_file "${CFG}" \
    --workers  8

# ── Step 4: 데이터 통계 확인 ─────────────────────────────────────
echo ""
echo "[Step 4] 데이터 통계..."
"${PYTHON}" - << 'PYEOF'
import pickle, pathlib, numpy as np
data = pathlib.Path("data/custom_v4_clean_20k")
for split in ["train", "val"]:
    pkl = data / f"custom_infos_{split}.pkl"
    if not pkl.exists(): continue
    infos = pickle.load(open(pkl, "rb"))
    counts, barrel_z, barrel_dist = {}, [], []
    for info in infos:
        names = info.get("annos", {}).get("name", [])
        boxes = info.get("annos", {}).get("gt_boxes_lidar", [])
        for n in names: counts[n] = counts.get(n, 0) + 1
        for i, n in enumerate(names):
            if n == "Barrel":
                barrel_z.append(boxes[i][2])
                barrel_dist.append(np.sqrt(boxes[i][0]**2 + boxes[i][1]**2))
    print(f"[{split}] frames={len(infos)}  objects={counts}")
    if barrel_z:
        bd = np.array(barrel_dist)
        near = np.sum(bd <= 12); mid = np.sum((bd > 12) & (bd <= 25))
        far  = np.sum((bd > 25) & (bd <= 40)); vfar = np.sum(bd > 40)
        total = len(bd)
        print(f"  barrel z_avg={np.mean(barrel_z):.3f}")
        print(f"  dist: 5-12m={near}({near/total*100:.0f}%) 12-25m={mid}({mid/total*100:.0f}%) 25-40m={far}({far/total*100:.0f}%) >40m={vfar}({vfar/total*100:.0f}%)")
PYEOF

# ── Step 5: 학습 ──────────────────────────────────────────────────
echo ""
echo "[Step 5] 학습 시작..."
"${PYTHON}" -u tools/train.py \
    --cfg_file   "${CFG}" \
    --batch_size 8 \
    --epochs     80 \
    --extra_tag  v4_clean_20k_e80_bs8

echo ""
echo "[완료]"
