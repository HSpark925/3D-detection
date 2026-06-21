#!/usr/bin/env python3
"""
Convert the CARLA Mcity LiDAR dataset to OpenPCDet custom dataset format.

Input dataset from collect_mcity_bbox_bin_20k.py:
  velodyne/000000.bin      float32 Nx4: x y z intensity
  labels/000000.txt        class h w l x y z yaw

Output OpenPCDet custom format:
  points/000000.npy        float32 Nx4: x y z intensity
  labels/000000.txt        x y z dx dy dz heading class
  ImageSets/train.txt
  ImageSets/val.txt
  ImageSets/test.txt

By default this flips CARLA LiDAR y to OpenPCDet's usual LiDAR convention:
  points: (x, y, z) -> (x, -y, z)
  boxes:  (x, y, z, yaw) -> (x, -y, z, -yaw)
"""

import argparse
import json
import math
import random
import shutil
from pathlib import Path

import numpy as np


DEFAULT_CLASS_MAP = {
    "Car": "Car",
    "Pedestrian": "Pedestrian",
    "Barrel": "Barrel",
}


def mkdir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def parse_class_map(value):
    class_map = {}
    if not value:
        return dict(DEFAULT_CLASS_MAP)
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise argparse.ArgumentTypeError("Expected comma-separated input=output class pairs")
        src, dst = item.split("=", 1)
        class_map[src.strip()] = dst.strip()
    return class_map


def normalize_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def convert_points(bin_path, out_path, flip_y=True):
    points = np.fromfile(str(bin_path), dtype=np.float32)
    if points.size % 4 != 0:
        raise ValueError(f"Invalid point cloud size: {bin_path}")
    points = points.reshape((-1, 4)).copy()
    if flip_y:
        points[:, 1] *= -1.0
    np.save(str(out_path), points.astype(np.float32))
    return points.shape[0]


def convert_label_line(line, class_map, flip_y=True):
    parts = line.strip().split()
    if len(parts) != 8:
        return None

    src_cls = parts[0]
    if src_cls not in class_map:
        return None
    dst_cls = class_map[src_cls]

    try:
        height, width, length, x, y, z, yaw = [float(v) for v in parts[1:]]
    except ValueError:
        return None

    if flip_y:
        y = -y
        yaw = -yaw

    yaw = normalize_angle(yaw)
    dx, dy, dz = length, width, height

    return f"{x:.4f} {y:.4f} {z:.4f} {dx:.4f} {dy:.4f} {dz:.4f} {yaw:.6f} {dst_cls}"


def convert_labels(label_path, out_path, class_map, flip_y=True):
    converted = []
    if label_path.exists():
        with open(label_path) as f:
            for line in f:
                converted_line = convert_label_line(line, class_map, flip_y=flip_y)
                if converted_line is not None:
                    converted.append(converted_line)

    with open(out_path, "w") as f:
        f.write("\n".join(converted))
    return len(converted)


def write_split(path, ids):
    with open(path, "w") as f:
        f.write("\n".join(ids))
        if ids:
            f.write("\n")


def make_splits(frame_ids, train_ratio, val_ratio, seed):
    frame_ids = list(frame_ids)
    rng = random.Random(seed)
    rng.shuffle(frame_ids)

    n = len(frame_ids)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))

    train_ids = sorted(frame_ids[:n_train])
    val_ids = sorted(frame_ids[n_train : n_train + n_val])
    test_ids = sorted(frame_ids[n_train + n_val :])
    return train_ids, val_ids, test_ids


def frame_ids_from_dataset(dataset_dir):
    velodyne_dir = dataset_dir / "velodyne"
    label_dir = dataset_dir / "labels"
    ids = []
    for bin_path in sorted(velodyne_dir.glob("*.bin")):
        frame_id = bin_path.stem
        if (label_dir / f"{frame_id}.txt").exists():
            ids.append(frame_id)
    return ids


def main():
    parser = argparse.ArgumentParser(description="Prepare Mcity dataset for OpenPCDet custom training.")
    parser.add_argument("--dataset", required=True, help="Input dataset_mcity path")
    parser.add_argument("--out", required=True, help="Output OpenPCDet data/custom-like path")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class-map", type=parse_class_map, default=DEFAULT_CLASS_MAP)
    parser.add_argument("--no-flip-y", action="store_true")
    parser.add_argument("--copy-metadata", action="store_true")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    out_dir = Path(args.out)
    points_dir = out_dir / "points"
    labels_dir = out_dir / "labels"
    image_sets_dir = out_dir / "ImageSets"

    mkdir(points_dir)
    mkdir(labels_dir)
    mkdir(image_sets_dir)

    frame_ids = frame_ids_from_dataset(dataset_dir)
    if not frame_ids:
        raise RuntimeError(f"No paired velodyne/label files found in {dataset_dir}")

    flip_y = not args.no_flip_y
    class_counts = {dst: 0 for dst in args.class_map.values()}
    total_points = 0

    for idx, frame_id in enumerate(frame_ids):
        total_points += convert_points(
            dataset_dir / "velodyne" / f"{frame_id}.bin",
            points_dir / f"{frame_id}.npy",
            flip_y=flip_y,
        )
        num_labels = convert_labels(
            dataset_dir / "labels" / f"{frame_id}.txt",
            labels_dir / f"{frame_id}.txt",
            args.class_map,
            flip_y=flip_y,
        )

        with open(labels_dir / f"{frame_id}.txt") as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    class_counts[parts[-1]] = class_counts.get(parts[-1], 0) + 1

        if (idx + 1) % 1000 == 0:
            print(f"Converted {idx + 1}/{len(frame_ids)} frames")

    train_ids, val_ids, test_ids = make_splits(frame_ids, args.train_ratio, args.val_ratio, args.seed)
    write_split(image_sets_dir / "train.txt", train_ids)
    write_split(image_sets_dir / "val.txt", val_ids)
    write_split(image_sets_dir / "test.txt", test_ids)

    if args.copy_metadata and (dataset_dir / "metadata.json").exists():
        shutil.copy2(dataset_dir / "metadata.json", out_dir / "source_metadata.json")

    summary = {
        "source_dataset": str(dataset_dir),
        "output_dataset": str(out_dir),
        "num_frames": len(frame_ids),
        "num_train": len(train_ids),
        "num_val": len(val_ids),
        "num_test": len(test_ids),
        "average_points_per_frame": total_points / len(frame_ids),
        "class_map": args.class_map,
        "class_counts": class_counts,
        "flip_y": flip_y,
        "label_format": "x y z dx dy dz heading class",
        "point_format": "x y z intensity",
    }
    with open(out_dir / "mcity_openpcdet_summary.json", "w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
