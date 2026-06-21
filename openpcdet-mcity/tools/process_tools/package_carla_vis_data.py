"""
Package carla_mcity inference results: lidar points + GT labels + predictions.

GT label format (per line): name h w l x y z yaw
Output npz keys:
    points       float32 (N, 4)   x, y, z, intensity
    gt_boxes     float32 (M, 7)   x, y, z, l, w, h, yaw
    gt_names     str     (M,)
    pred_boxes   float32 (K, 7)
    pred_scores  float32 (K,)
    pred_names   str     (K,)

Usage:
    python tools/process_tools/package_carla_vis_data.py \
        --frame_list  output/unseen_sim_frame_ids.txt \
        --velodyne    /users/PAS2119/integin1212/carla_mcity/dataset_mcity/velodyne \
        --labels      /users/PAS2119/integin1212/carla_mcity/dataset_mcity/labels \
        --preds_pkl   output/infer_unseen_sim_ep60/predictions.pkl \
        --out_dir     output/vis_data/unseen_sim_ep60
"""

import argparse
import pickle
from pathlib import Path

import numpy as np


def parse_gt_label(label_path):
    names, boxes = [], []
    if not label_path.exists():
        return np.array([]), np.zeros((0, 7), dtype=np.float32)
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 8:
                continue
            name = parts[0]
            h, w, l = float(parts[1]), float(parts[2]), float(parts[3])
            x, y, z, yaw = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
            names.append(name)
            boxes.append([x, y, z, l, w, h, yaw])
    if not names:
        return np.array([]), np.zeros((0, 7), dtype=np.float32)
    return np.array(names), np.array(boxes, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--frame_list', required=True)
    parser.add_argument('--velodyne',   required=True)
    parser.add_argument('--labels',     required=True)
    parser.add_argument('--preds_pkl',  required=True)
    parser.add_argument('--out_dir',    required=True)
    args = parser.parse_args()

    with open(args.frame_list) as f:
        frame_ids = [l.strip() for l in f if l.strip()]

    with open(args.preds_pkl, 'rb') as f:
        preds = pickle.load(f)
    pred_by_id = {p['frame_id']: p for p in preds}

    velodyne_dir = Path(args.velodyne)
    labels_dir   = Path(args.labels)
    out_dir      = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    missing, saved = 0, 0
    for frame_id in frame_ids:
        bin_path = velodyne_dir / f'{frame_id}.bin'
        if not bin_path.exists():
            missing += 1
            continue

        points   = np.fromfile(str(bin_path), dtype=np.float32).reshape(-1, 4)
        gt_names, gt_boxes = parse_gt_label(labels_dir / f'{frame_id}.txt')

        p = pred_by_id.get(frame_id, None)
        if p is not None:
            pred_boxes  = p['boxes_lidar'].astype(np.float32)
            pred_scores = p['score'].astype(np.float32)
            pred_names  = np.array(p['name'])
        else:
            pred_boxes  = np.zeros((0, 7), dtype=np.float32)
            pred_scores = np.zeros((0,),   dtype=np.float32)
            pred_names  = np.array([])

        np.savez_compressed(
            out_dir / f'{frame_id}.npz',
            points=points,
            gt_boxes=gt_boxes,
            gt_names=gt_names,
            pred_boxes=pred_boxes,
            pred_scores=pred_scores,
            pred_names=pred_names,
        )
        saved += 1

    print(f'Done. Saved {saved}/{len(frame_ids)} frames → {out_dir}')
    if missing:
        print(f'  Missing lidar: {missing}')


if __name__ == '__main__':
    main()
