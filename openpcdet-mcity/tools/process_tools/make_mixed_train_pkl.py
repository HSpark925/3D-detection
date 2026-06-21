"""
Generate mixed train pkl for sim-real co-training (guide §6).

Real frames (real_* prefix) are repeated K times so that:
    real_effective / (real_effective + sim) ≈ target_real_fraction (30%)

Usage:
    python tools/process_tools/make_mixed_train_pkl.py
"""

import math
import pickle
from pathlib import Path

DATA_ROOT            = Path(__file__).resolve().parents[2] / 'data' / 'cotrain_v7_allclass'
SRC_PKL              = DATA_ROOT / 'custom_infos_train.pkl'
DST_PKL              = DATA_ROOT / 'custom_infos_train_mixed_K11.pkl'
TARGET_REAL_FRACTION = 0.30


def main():
    with open(SRC_PKL, 'rb') as f:
        infos = pickle.load(f)

    real = [i for i in infos if i['point_cloud']['lidar_idx'].startswith('real_')]
    sim  = [i for i in infos if not i['point_cloud']['lidar_idx'].startswith('real_')]

    K = math.ceil(
        (TARGET_REAL_FRACTION / (1.0 - TARGET_REAL_FRACTION)) * len(sim) / len(real)
    )
    K = max(K, 1)

    real_eff = len(real) * K
    total    = real_eff + len(sim)

    print('[make_mixed_train_pkl]')
    print(f'  real frames   : {len(real)}')
    print(f'  sim  frames   : {len(sim)}')
    print(f'  repeat K      : {K}')
    print(f'  real_effective: {real_eff}')
    print(f'  total         : {total}')
    print(f'  actual real % : {100 * real_eff / total:.1f}%  (target {TARGET_REAL_FRACTION*100:.0f}%)')

    mixed = real * K + sim  # real repeated K times first, then all sim

    with open(DST_PKL, 'wb') as f:
        pickle.dump(mixed, f)

    print(f'\n  Saved -> {DST_PKL}')


if __name__ == '__main__':
    main()
