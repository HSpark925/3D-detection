"""
Package sanity-check inference results (pred + GT + lidar) into npz files and zip.

Handles three splits:
  real_barrel_val   -- dedicated info pkl exists
  kitti_car_ped_val -- dedicated info pkl exists
  sim_200           -- filters train info pkl by inferred frame ids

Usage:
  cd /users/PAS2119/integin1212/OpenPCDet_mcity_clean
  python tools/process_tools/package_sanity_check.py
"""

import pickle
import subprocess
from pathlib import Path

ROOT        = Path(__file__).resolve().parents[2]
DATA        = ROOT / 'data/cotrain_v7_allclass'
INFER_OUT   = ROOT / 'output/sanity_check'
VIS_OUT     = ROOT / 'output/sanity_check_vis'
VELODYNE    = DATA / 'velodyne'
PKG_SCRIPT  = Path(__file__).parent / 'package_vis_data.py'


def load_pkl(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def save_pkl(obj, path):
    with open(path, 'wb') as f:
        pickle.dump(obj, f)


def make_sim_infos_pkl(preds_pkl: Path, train_infos_pkl: Path, out_pkl: Path):
    """Filter train infos to only frames that appear in sim predictions."""
    preds = load_pkl(preds_pkl)
    inferred_ids = {p['frame_id'] for p in preds}

    all_infos = load_pkl(train_infos_pkl)
    sim_infos = [
        info for info in all_infos
        if info['point_cloud']['lidar_idx'] in inferred_ids
    ]
    save_pkl(sim_infos, out_pkl)
    print(f'  Filtered sim infos: {len(sim_infos)} / {len(all_infos)} frames')
    return out_pkl


def run_package(infos_pkl, preds_pkl, out_dir):
    cmd = [
        'python', str(PKG_SCRIPT),
        '--infos_pkl', str(infos_pkl),
        '--preds_pkl',  str(preds_pkl),
        '--velodyne',   str(VELODYNE),
        '--out_dir',    str(out_dir),
    ]
    subprocess.run(cmd, check=True)


def main():
    VIS_OUT.mkdir(parents=True, exist_ok=True)

    # ── 1. real barrel val ────────────────────────────────────────────────────
    print('\n[1/3] real_barrel_val')
    run_package(
        infos_pkl = DATA / 'custom_infos_real_barrel_val.pkl',
        preds_pkl = INFER_OUT / 'real_barrel_val_e80/predictions.pkl',
        out_dir   = VIS_OUT / 'real_barrel_val',
    )

    # ── 2. kitti car/ped val ──────────────────────────────────────────────────
    print('\n[2/3] kitti_car_ped_val')
    run_package(
        infos_pkl = DATA / 'custom_infos_kitti_car_ped_val.pkl',
        preds_pkl = INFER_OUT / 'kitti_car_ped_val_e80/predictions.pkl',
        out_dir   = VIS_OUT / 'kitti_car_ped_val',
    )

    # ── 3. sim 200 frames ─────────────────────────────────────────────────────
    print('\n[3/3] sim_200')
    sim_infos_pkl = VIS_OUT / 'sim_infos_200.pkl'
    make_sim_infos_pkl(
        preds_pkl       = INFER_OUT / 'sim_200_e80/predictions.pkl',
        train_infos_pkl = DATA / 'custom_infos_train.pkl',
        out_pkl         = sim_infos_pkl,
    )
    run_package(
        infos_pkl = sim_infos_pkl,
        preds_pkl = INFER_OUT / 'sim_200_e80/predictions.pkl',
        out_dir   = VIS_OUT / 'sim_200',
    )

    # ── 4. zip ────────────────────────────────────────────────────────────────
    archive = ROOT / 'output/sanity_check_vis_e80.tar.gz'
    print(f'\n[zip] {archive}')
    subprocess.run(
        ['tar', '-czf', str(archive), '-C', str(VIS_OUT.parent), VIS_OUT.name],
        check=True
    )
    size_mb = archive.stat().st_size / 1e6
    print(f'Done. Archive: {archive}  ({size_mb:.1f} MB)')


if __name__ == '__main__':
    main()
