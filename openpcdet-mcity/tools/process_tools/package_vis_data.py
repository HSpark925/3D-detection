"""
Package lidar points + GT + predictions into per-frame .npz files for local visualization.

Usage:
    python tools/process_tools/package_vis_data.py \
        --infos_pkl  data/cotrain_v7_allclass/custom_infos_kitti_car_ped_val.pkl \
        --preds_pkl  output/predictions/simreal_30_70_K11_ep60/kitti_car_ped_val/predictions.pkl \
        --velodyne   data/cotrain_v7_allclass/velodyne \
        --out_dir    output/vis_data/kitti_car_ped_val

    python tools/process_tools/package_vis_data.py \
        --infos_pkl  data/cotrain_v7_allclass/custom_infos_real_barrel_val.pkl \
        --preds_pkl  output/predictions/simreal_30_70_K11_ep60/real_barrel_val/predictions.pkl \
        --velodyne   data/cotrain_v7_allclass/velodyne \
        --out_dir    output/vis_data/real_barrel_val

Each .npz contains:
    points       float32 (N,4)  x,y,z,intensity
    gt_boxes     float32 (M,7)  x,y,z,dx,dy,dz,heading
    gt_names     str    (M,)
    pred_boxes   float32 (K,7)
    pred_scores  float32 (K,)
    pred_names   str    (K,)
"""

import argparse
import pickle
from pathlib import Path

import numpy as np


def load_pkl(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--infos_pkl',  required=True)
    parser.add_argument('--preds_pkl',  required=True)
    parser.add_argument('--velodyne',   required=True, help='directory with .bin files')
    parser.add_argument('--out_dir',    required=True)
    args = parser.parse_args()

    infos = load_pkl(args.infos_pkl)
    preds = load_pkl(args.preds_pkl)
    velodyne_dir = Path(args.velodyne)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # index predictions by frame_id
    pred_by_id = {p['frame_id']: p for p in preds}

    missing_pts, missing_pred = 0, 0
    for info in infos:
        frame_id = info['point_cloud']['lidar_idx']
        bin_path = velodyne_dir / f'{frame_id}.bin'

        if not bin_path.exists():
            print(f'[WARN] lidar not found: {bin_path}')
            missing_pts += 1
            continue

        points = np.fromfile(str(bin_path), dtype=np.float32).reshape(-1, 4)

        annos = info['annos']
        gt_boxes = annos['gt_boxes_lidar'].astype(np.float32) if len(annos['name']) > 0 else np.zeros((0, 7), dtype=np.float32)
        gt_names = np.array(annos['name'])

        if frame_id not in pred_by_id:
            print(f'[WARN] prediction not found for frame: {frame_id}')
            missing_pred += 1
            pred_boxes  = np.zeros((0, 7), dtype=np.float32)
            pred_scores = np.zeros((0,),   dtype=np.float32)
            pred_names  = np.array([])
        else:
            p = pred_by_id[frame_id]
            pred_boxes  = p['boxes_lidar'].astype(np.float32)
            pred_scores = p['score'].astype(np.float32)
            pred_names  = np.array(p['name'])

        np.savez_compressed(
            out_dir / f'{frame_id}.npz',
            points=points,
            gt_boxes=gt_boxes,
            gt_names=gt_names,
            pred_boxes=pred_boxes,
            pred_scores=pred_scores,
            pred_names=pred_names,
        )

    total = len(infos)
    saved = total - missing_pts
    print(f'\nDone. Saved {saved}/{total} frames to {out_dir}')
    if missing_pts:  print(f'  Missing lidar:  {missing_pts}')
    if missing_pred: print(f'  Missing pred:   {missing_pred}')


if __name__ == '__main__':
    main()
