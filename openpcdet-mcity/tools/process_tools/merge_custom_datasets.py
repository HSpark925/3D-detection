#!/usr/bin/env python3
import argparse
import json
import random
import shutil
from pathlib import Path


def read_ids(path):
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def write_ids(path, ids):
    path.write_text("\n".join(ids) + ("\n" if ids else ""))


def copy_split(src_root, dst_root, prefix, split_name):
    ids = read_ids(src_root / "ImageSets" / f"{split_name}.txt")
    out_ids = []
    for sample_id in ids:
        new_id = f"{prefix}_{sample_id}"
        shutil.copy2(src_root / "points" / f"{sample_id}.npy", dst_root / "points" / f"{new_id}.npy")
        shutil.copy2(src_root / "labels" / f"{sample_id}.txt", dst_root / "labels" / f"{new_id}.txt")
        out_ids.append(new_id)
    return out_ids


def count_labels(root, ids):
    counts = {}
    for sample_id in ids:
        label_path = root / "labels" / f"{sample_id}.txt"
        if not label_path.exists():
            continue
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if parts:
                counts[parts[-1]] = counts.get(parts[-1], 0) + 1
    return counts


def main():
    parser = argparse.ArgumentParser(description="Merge OpenPCDet custom datasets with stable id prefixes.")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source", action="append", required=True, help="prefix:path")
    parser.add_argument("--train-subset-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = args.out
    for subdir in ("points", "labels", "ImageSets"):
        (out / subdir).mkdir(parents=True, exist_ok=True)

    train_ids = []
    val_ids = []
    sources = []
    for item in args.source:
        if ":" not in item:
            raise ValueError(f"Expected prefix:path source, got {item}")
        prefix, src = item.split(":", 1)
        src_root = Path(src)
        if not (src_root / "points").is_dir() or not (src_root / "labels").is_dir():
            raise FileNotFoundError(f"Invalid source dataset: {src_root}")
        cur_train = copy_split(src_root, out, prefix, "train")
        cur_val = copy_split(src_root, out, prefix, "val")
        train_ids.extend(cur_train)
        val_ids.extend(cur_val)
        sources.append({"prefix": prefix, "path": str(src_root), "train": len(cur_train), "val": len(cur_val)})

    write_ids(out / "ImageSets" / "train.txt", sorted(train_ids))
    write_ids(out / "ImageSets" / "val.txt", sorted(val_ids))
    write_ids(out / "ImageSets" / "test.txt", [])

    rng = random.Random(args.seed)
    train_subset = list(train_ids)
    rng.shuffle(train_subset)
    keep = int(round(len(train_subset) * args.train_subset_ratio))
    train_subset = sorted(train_subset[:keep])
    write_ids(out / "ImageSets" / "train_20p.txt", train_subset)

    all_ids = train_ids + val_ids
    summary = {
        "output_dataset": str(out),
        "sources": sources,
        "num_frames": len(all_ids),
        "num_train": len(train_ids),
        "num_val": len(val_ids),
        "num_train_20p": len(train_subset),
        "train_subset_ratio": args.train_subset_ratio,
        "seed": args.seed,
        "class_counts_all": count_labels(out, all_ids),
        "class_counts_train_20p": count_labels(out, train_subset),
    }
    (out / "merge_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
