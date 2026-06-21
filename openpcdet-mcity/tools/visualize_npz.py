#!/usr/bin/env python3
"""Visualize per-frame .npz files produced by package_vis_data.py."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visual_utils import open3d_vis_utils as V

CLASS_COLORS = {'Car': 1, 'Pedestrian': 2, 'Barrel': 3}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--npz_dir', type=str, required=True, help='Directory of .npz files')
    parser.add_argument('--frame_id', type=str, default=None, help='Single frame to show, e.g. kitti_val_000005')
    parser.add_argument('--score_thresh', type=float, default=0.3)
    parser.add_argument('--show_gt', action='store_true', default=True)
    return parser.parse_args()


def vis_npz(npz_path, score_thresh, show_gt):
    data = np.load(npz_path, allow_pickle=True)
    points = data['points'][:, :3]

    pred_boxes = data['pred_boxes']
    pred_scores = data['pred_scores']
    pred_names = data['pred_names']

    mask = pred_scores >= score_thresh
    pred_boxes = pred_boxes[mask]
    pred_scores = pred_scores[mask]
    pred_names = pred_names[mask]
    pred_labels = np.array([CLASS_COLORS.get(n, 1) for n in pred_names])

    gt_boxes = data['gt_boxes'] if show_gt else None

    print(f'\n[{npz_path.stem}]  GT={len(data["gt_boxes"])}  Pred={mask.sum()} (thresh={score_thresh})')
    for n, s in zip(pred_names, pred_scores):
        print(f'  {n}  {s:.3f}')

    V.draw_scenes(
        points=points,
        gt_boxes=gt_boxes,
        ref_boxes=pred_boxes,
        ref_labels=pred_labels,
        ref_scores=pred_scores,
    )


def main():
    args = parse_args()
    npz_dir = Path(args.npz_dir)

    if args.frame_id:
        vis_npz(npz_dir / f'{args.frame_id}.npz', args.score_thresh, args.show_gt)
    else:
        for npz_path in sorted(npz_dir.glob('*.npz')):
            vis_npz(npz_path, args.score_thresh, args.show_gt)


if __name__ == '__main__':
    main()
