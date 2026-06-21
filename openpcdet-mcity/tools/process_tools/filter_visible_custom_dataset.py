#!/usr/bin/env python3
import argparse
import json
import math
import pickle
import shutil
from pathlib import Path

import numpy as np


DEFAULT_MIN_POINTS = {
    'Car': 5,
    'Pedestrian': 1,
    'Barrel': 1,
}


def parse_min_points(value):
    thresholds = dict(DEFAULT_MIN_POINTS)
    if not value:
        return thresholds
    for item in value.split(','):
        cls, count = item.split(':', 1)
        thresholds[cls.strip()] = int(count)
    return thresholds


def normalize_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def points_in_box_count(points, box):
    x, y, z, dx, dy, dz, yaw = box
    radius_xy = math.sqrt((dx / 2.0) ** 2 + (dy / 2.0) ** 2)
    xyz = points[:, :3]
    near = (
        (np.abs(xyz[:, 0] - x) <= radius_xy)
        & (np.abs(xyz[:, 1] - y) <= radius_xy)
        & (np.abs(xyz[:, 2] - z) <= dz / 2.0)
    )
    if not near.any():
        return 0

    rel = xyz[near] - np.array([x, y, z], dtype=np.float32)
    c = math.cos(-yaw)
    s = math.sin(-yaw)
    local_x = rel[:, 0] * c - rel[:, 1] * s
    local_y = rel[:, 0] * s + rel[:, 1] * c
    local_z = rel[:, 2]
    mask = (
        (np.abs(local_x) <= dx / 2.0)
        & (np.abs(local_y) <= dy / 2.0)
        & (np.abs(local_z) <= dz / 2.0)
    )
    return int(mask.sum())


def load_label(label_path):
    boxes = []
    names = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 8:
            continue
        try:
            box = [float(x) for x in parts[:7]]
        except ValueError:
            continue
        if not np.isfinite(box).all():
            continue
        if min(box[3:6]) <= 0:
            continue
        box[6] = normalize_angle(box[6])
        boxes.append(box)
        names.append(parts[7])
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 7), np.asarray(names)


def write_label(path, boxes, names):
    lines = []
    for box, name in zip(boxes, names):
        lines.append(
            f'{box[0]:.4f} {box[1]:.4f} {box[2]:.4f} '
            f'{box[3]:.4f} {box[4]:.4f} {box[5]:.4f} {box[6]:.6f} {name}'
        )
    path.write_text('\n'.join(lines) + ('\n' if lines else ''))


def link_or_copy(src, dst, mode):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == 'symlink':
        dst.symlink_to(src.resolve())
    elif mode == 'hardlink':
        try:
            dst.hardlink_to(src)
        except OSError:
            shutil.copy2(src, dst)
    elif mode == 'copy':
        shutil.copy2(src, dst)
    else:
        raise ValueError(f'Unknown point mode: {mode}')


def read_split(path):
    if not path.exists():
        return []
    return [x.strip() for x in path.read_text().splitlines() if x.strip()]


def write_infos(out_root, split_name, sample_ids, num_features):
    infos = []
    for sample_id in sample_ids:
        boxes, names = load_label(out_root / 'labels' / f'{sample_id}.txt')
        infos.append({
            'point_cloud': {'num_features': num_features, 'lidar_idx': sample_id},
            'annos': {'name': names, 'gt_boxes_lidar': boxes[:, :7]},
        })
    with (out_root / f'custom_infos_{split_name}.pkl').open('wb') as f:
        pickle.dump(infos, f, protocol=4)


def main():
    parser = argparse.ArgumentParser(description='Create a visible-GT OpenPCDet custom dataset.')
    parser.add_argument('--src', type=Path, default=Path('data/custom_anchor_v2'))
    parser.add_argument('--dst', type=Path, default=Path('data/custom_anchor_v2_visible'))
    parser.add_argument('--min-points', type=parse_min_points, default=DEFAULT_MIN_POINTS)
    parser.add_argument('--point-mode', choices=['symlink', 'hardlink', 'copy'], default='symlink')
    parser.add_argument('--num-features', type=int, default=4)
    args = parser.parse_args()

    src = args.src
    dst = args.dst
    (dst / 'points').mkdir(parents=True, exist_ok=True)
    (dst / 'labels').mkdir(parents=True, exist_ok=True)
    (dst / 'ImageSets').mkdir(parents=True, exist_ok=True)

    frame_ids = sorted(p.stem for p in (src / 'points').glob('*.npy'))
    class_before = {}
    class_after = {}
    empty_frames = 0
    per_class_points = {}

    for i, sample_id in enumerate(frame_ids, start=1):
        points = np.load(src / 'points' / f'{sample_id}.npy')
        boxes, names = load_label(src / 'labels' / f'{sample_id}.txt')

        keep = []
        for box, name in zip(boxes, names):
            name = str(name)
            class_before[name] = class_before.get(name, 0) + 1
            count = points_in_box_count(points, box)
            per_class_points.setdefault(name, []).append(count)
            if count >= args.min_points.get(name, 1):
                keep.append(True)
                class_after[name] = class_after.get(name, 0) + 1
            else:
                keep.append(False)

        keep = np.asarray(keep, dtype=bool)
        if len(keep) == 0 or not keep.any():
            empty_frames += 1
        write_label(dst / 'labels' / f'{sample_id}.txt', boxes[keep], names[keep])
        link_or_copy(src / 'points' / f'{sample_id}.npy', dst / 'points' / f'{sample_id}.npy', args.point_mode)

        if i % 1000 == 0:
            print(f'Processed {i}/{len(frame_ids)} frames', flush=True)

    for split_path in sorted((src / 'ImageSets').glob('*.txt')):
        shutil.copy2(split_path, dst / 'ImageSets' / split_path.name)
        split_name = split_path.stem
        write_infos(dst, split_name, read_split(split_path), args.num_features)

    if (src / 'source_metadata.json').exists():
        shutil.copy2(src / 'source_metadata.json', dst / 'source_metadata.json')

    point_stats = {}
    for cls, counts in per_class_points.items():
        arr = np.asarray(counts, dtype=np.float32)
        point_stats[cls] = {
            'mean': float(arr.mean()) if arr.size else 0.0,
            'median': float(np.median(arr)) if arr.size else 0.0,
            'zero_count': int((arr == 0).sum()),
        }

    summary = {
        'source_dataset': str(src),
        'output_dataset': str(dst),
        'num_frames': len(frame_ids),
        'empty_frames_after_filter': empty_frames,
        'min_points': args.min_points,
        'point_mode': args.point_mode,
        'class_counts_before': class_before,
        'class_counts_after': class_after,
        'points_in_box_stats_before_filter': point_stats,
        'label_format': 'x y z dx dy dz heading class',
        'point_format': 'x y z intensity',
    }
    (dst / 'mcity_visible_filter_summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
