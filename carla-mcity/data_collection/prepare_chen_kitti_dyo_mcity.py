#!/usr/bin/env python3
"""
Prepare CARLA Mcity data for Chen's KittiDyoDataset OpenPCDet pipeline.

Chen's dataset class expects:
  data/kitti_dyo/
    ImageSets/train.txt
    ImageSets/val.txt
    training/velodyne/000000.bin
    training/label_2/000000.txt

For LiDAR-style labels, Chen's parser reads KITTI-like rows with:
  class ... h w l x y z heading

This script writes 15-field KITTI-like labels from the collector labels:
  class h w l x y z yaw
"""

import argparse
import json
import math
import random
import shutil
from pathlib import Path


CLASS_MAP = {
    "Car": "Car",
    "Pedestrian": "Pedestrian",
    "Barrel": "TrafficBarrel",
}


def mkdir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def normalize_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def convert_label_line(line, flip_y=True):
    parts = line.strip().split()
    if len(parts) != 8:
        return None

    src_cls = parts[0]
    if src_cls not in CLASS_MAP:
        return None

    try:
        h, w, l, x, y, z, yaw = [float(v) for v in parts[1:]]
    except ValueError:
        return None

    if flip_y:
        y = -y
        yaw = -yaw
    yaw = normalize_angle(yaw)

    # KITTI-like placeholders:
    # type truncation occlusion alpha bbox_left bbox_top bbox_right bbox_bottom h w l x y z ry
    return (
        f"{CLASS_MAP[src_cls]} 0.00 0 -10.00 "
        f"0.00 0.00 0.00 0.00 "
        f"{h:.4f} {w:.4f} {l:.4f} {x:.4f} {y:.4f} {z:.4f} {yaw:.6f}"
    )


def frame_ids(dataset_dir):
    ids = []
    for bin_path in sorted((dataset_dir / "velodyne").glob("*.bin")):
        if (dataset_dir / "labels" / f"{bin_path.stem}.txt").exists():
            ids.append(bin_path.stem)
    return ids


def make_splits(ids, train_ratio, val_ratio, seed):
    ids = list(ids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    return (
        sorted(ids[:n_train]),
        sorted(ids[n_train : n_train + n_val]),
        sorted(ids[n_train + n_val :]),
    )


def write_split(path, ids):
    with open(path, "w") as f:
        f.write("\n".join(ids))
        if ids:
            f.write("\n")


def main():
    parser = argparse.ArgumentParser(description="Prepare Mcity data for Chen KittiDyoDataset.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-flip-y", action="store_true")
    parser.add_argument("--copy", action="store_true", help="Copy .bin files instead of symlinking")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset).resolve()
    out_dir = Path(args.out).resolve()
    velodyne_out = out_dir / "training" / "velodyne"
    label_out = out_dir / "training" / "label_2"
    image_sets = out_dir / "ImageSets"

    mkdir(velodyne_out)
    mkdir(label_out)
    mkdir(image_sets)

    ids = frame_ids(dataset_dir)
    if not ids:
        raise RuntimeError(f"No paired files found in {dataset_dir}")

    flip_y = not args.no_flip_y
    class_counts = {v: 0 for v in CLASS_MAP.values()}

    for i, frame_id in enumerate(ids):
        src_bin = dataset_dir / "velodyne" / f"{frame_id}.bin"
        dst_bin = velodyne_out / f"{frame_id}.bin"
        if not dst_bin.exists():
            if args.copy:
                shutil.copy2(src_bin, dst_bin)
            else:
                dst_bin.symlink_to(src_bin)

        converted = []
        with open(dataset_dir / "labels" / f"{frame_id}.txt") as f:
            for line in f:
                converted_line = convert_label_line(line, flip_y=flip_y)
                if converted_line is None:
                    continue
                converted.append(converted_line)
                cls = converted_line.split()[0]
                class_counts[cls] = class_counts.get(cls, 0) + 1

        with open(label_out / f"{frame_id}.txt", "w") as f:
            f.write("\n".join(converted))

        if (i + 1) % 1000 == 0:
            print(f"Prepared {i + 1}/{len(ids)} frames")

    train_ids, val_ids, test_ids = make_splits(ids, args.train_ratio, args.val_ratio, args.seed)
    write_split(image_sets / "train.txt", train_ids)
    write_split(image_sets / "val.txt", val_ids)
    write_split(image_sets / "test.txt", test_ids)

    summary = {
        "source_dataset": str(dataset_dir),
        "output_dataset": str(out_dir),
        "num_frames": len(ids),
        "num_train": len(train_ids),
        "num_val": len(val_ids),
        "num_test": len(test_ids),
        "class_counts": class_counts,
        "class_map": CLASS_MAP,
        "flip_y": flip_y,
        "layout": "Chen KittiDyoDataset",
    }
    with open(out_dir / "mcity_chen_summary.json", "w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
