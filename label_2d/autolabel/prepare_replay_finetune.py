#!/usr/bin/env python3
"""Prepare top-1 pseudo labels and an 18-class replay fine-tune dataset."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import yaml
from tqdm import tqdm


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, help="Auto-label run with raw/accepted.jsonl.")
    parser.add_argument("--out-run", required=True, help="Filtered top-1 auto-label run to create.")
    parser.add_argument("--class-yaml",
                        default="/fs/ess/PAS2099/louis/label_2d/configs/data_640.yaml",
                        help="18-class YOLO data.yaml.")
    parser.add_argument("--old-data", required=True, help="Original 18-class YOLO dataset root.")
    parser.add_argument("--replay-count", type=int, default=1800, help="Old train images to replay.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    return parser.parse_args()


def list_images(path: Path) -> list[Path]:
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def read_names(path: Path) -> dict[int, str]:
    data = yaml.safe_load(path.read_text())
    names = data["names"]
    if isinstance(names, list):
        return {idx: name for idx, name in enumerate(names)}
    return {int(idx): name for idx, name in names.items()}


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


def yolo_line(det: dict[str, Any], width: int, height: int) -> str:
    x1, y1, x2, y2 = [float(v) for v in det["box_xyxy"]]
    x1 = min(max(x1, 0.0), width)
    x2 = min(max(x2, 0.0), width)
    y1 = min(max(y1, 0.0), height)
    y2 = min(max(y2, 0.0), height)
    cx = ((x1 + x2) / 2.0) / width
    cy = ((y1 + y2) / 2.0) / height
    bw = max(0.0, x2 - x1) / width
    bh = max(0.0, y2 - y1) / height
    return f'{int(det["class_id"])} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}'


def split_for_new(image_paths: list[Path], val_fraction: float) -> dict[str, str]:
    val_count = max(1 if len(image_paths) > 1 else 0, round(len(image_paths) * val_fraction))
    val_every = max(1, len(image_paths) // max(1, val_count)) if val_count else len(image_paths) + 1
    split_by_name: dict[str, str] = {}
    val_seen = 0
    for idx, image_path in enumerate(image_paths):
        split = "train"
        if val_count and idx % val_every == 0 and val_seen < val_count:
            split = "val"
            val_seen += 1
        split_by_name[image_path.name] = split
    return split_by_name


def top1_filter(source_run: Path, out_run: Path, names: dict[int, str], val_fraction: float) -> dict[str, Any]:
    summary = json.loads((source_run / "summary.json").read_text())
    frames_dir = Path(summary["frames_dir"]).resolve()
    image_paths = list_images(frames_dir)
    split_by_name = split_for_new(image_paths, val_fraction)

    if out_run.exists():
        shutil.rmtree(out_run)
    (out_run / "raw").mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        (out_run / "dataset" / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_run / "dataset" / "labels" / split).mkdir(parents=True, exist_ok=True)

    source_rows: dict[str, list[dict[str, Any]]] = {}
    with (source_run / "raw" / "accepted.jsonl").open() as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                source_rows[row["image"]] = row.get("detections", [])

    accepted_path = out_run / "raw" / "accepted.jsonl"
    detections_path = out_run / "raw" / "detections.jsonl"
    per_class = Counter()
    removed = 0
    split_images = Counter()
    split_boxes = Counter()

    with accepted_path.open("w") as acc_f, detections_path.open("w") as det_f:
        for image_path in tqdm(image_paths, desc="Filter top-1 pseudo labels", unit="frame"):
            by_class: dict[int, dict[str, Any]] = {}
            for det in source_rows.get(image_path.name, []):
                class_id = int(det["class_id"])
                if class_id not in {0, 1}:
                    continue
                prev = by_class.get(class_id)
                if prev is None or float(det.get("score", 0.0)) > float(prev.get("score", 0.0)):
                    by_class[class_id] = det
            filtered = [by_class[k] for k in sorted(by_class)]
            removed += max(0, len([d for d in source_rows.get(image_path.name, []) if int(d["class_id"]) in {0, 1}]) - len(filtered))
            for det in filtered:
                per_class[names[int(det["class_id"])]] += 1

            row = {"image": image_path.name, "detections": filtered}
            acc_f.write(json.dumps(row) + "\n")
            det_f.write(json.dumps(row) + "\n")

            split = split_by_name[image_path.name]
            link_or_copy(image_path, out_run / "dataset" / "images" / split / image_path.name)
            frame = cv2.imread(str(image_path))
            if frame is None:
                raise RuntimeError(f"Could not read image: {image_path}")
            height, width = frame.shape[:2]
            lines = [yolo_line(det, width, height) for det in filtered]
            (out_run / "dataset" / "labels" / split / f"{image_path.stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else "")
            )
            split_images[split] += 1
            split_boxes[split] += len(lines)

    dataset_yaml = {
        "path": str((out_run / "dataset").resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(names),
        "names": names,
    }
    (out_run / "dataset" / "data.yaml").write_text(yaml.safe_dump(dataset_yaml, sort_keys=False))
    filtered_summary = {
        "frames_dir": str(frames_dir),
        "source_run": str(source_run.resolve()),
        "out_dir": str(out_run.resolve()),
        "frames_seen": len(image_paths),
        "accepted_boxes_final": sum(per_class.values()),
        "per_class_boxes": dict(per_class),
        "removed_lower_conf_same_class_boxes": removed,
        "export": {
            "dataset_dir": str((out_run / "dataset").resolve()),
            "images": dict(split_images),
            "boxes": dict(split_boxes),
        },
    }
    (out_run / "summary.json").write_text(json.dumps(filtered_summary, indent=2) + "\n")
    return filtered_summary


def label_classes(label_path: Path) -> set[int]:
    classes = set()
    if not label_path.exists():
        return classes
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if parts:
            classes.add(int(float(parts[0])))
    return classes


def image_for_label(images_dir: Path, label_path: Path) -> Path | None:
    for ext in IMAGE_EXTS:
        candidate = images_dir / f"{label_path.stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def sample_replay(old_root: Path, replay_count: int, class_count: int, seed: int) -> list[Path]:
    rng = random.Random(seed)
    labels_dir = old_root / "labels" / "train"
    by_class: dict[int, list[Path]] = defaultdict(list)
    all_labels = sorted(labels_dir.glob("*.txt"))
    for label_path in all_labels:
        for class_id in label_classes(label_path):
            by_class[class_id].append(label_path)
    for paths in by_class.values():
        rng.shuffle(paths)

    selected: dict[Path, None] = {}
    quota = max(1, replay_count // max(1, class_count))
    for class_id in range(class_count):
        for label_path in by_class.get(class_id, [])[:quota]:
            selected[label_path] = None
            if len(selected) >= replay_count:
                return sorted(selected)

    remaining = all_labels[:]
    rng.shuffle(remaining)
    for label_path in remaining:
        selected[label_path] = None
        if len(selected) >= replay_count:
            break
    return sorted(selected)


def add_old_sample(old_root: Path, label_path: Path, out_root: Path, split: str, prefix: str) -> int:
    image_path = image_for_label(old_root / "images" / split, label_path)
    if image_path is None:
        return 0
    out_stem = f"{prefix}_{image_path.stem}"
    link_or_copy(image_path, out_root / "images" / split / f"{out_stem}{image_path.suffix}")
    link_or_copy(label_path, out_root / "labels" / split / f"{out_stem}.txt")
    return sum(1 for line in label_path.read_text().splitlines() if line.strip())


def build_mix(out_run: Path, old_root: Path, names: dict[int, str], replay_count: int, seed: int) -> dict[str, Any]:
    mix_root = out_run / "replay_mix_18cls"
    if mix_root.exists():
        shutil.rmtree(mix_root)
    for split in ("train", "val"):
        (mix_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (mix_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {"images": Counter(), "boxes": Counter()}
    new_dataset = out_run / "dataset"
    for split in ("train", "val"):
        for image_path in tqdm(list_images(new_dataset / "images" / split), desc=f"Add new {split}", unit="image"):
            out_stem = f"new_{image_path.stem}"
            label_path = new_dataset / "labels" / split / f"{image_path.stem}.txt"
            link_or_copy(image_path.resolve(), mix_root / "images" / split / f"{out_stem}{image_path.suffix}")
            link_or_copy(label_path.resolve(), mix_root / "labels" / split / f"{out_stem}.txt")
            counts["images"][split] += 1
            counts["boxes"][split] += sum(1 for line in label_path.read_text().splitlines() if line.strip())

    replay_labels = sample_replay(old_root, replay_count, len(names), seed)
    for label_path in tqdm(replay_labels, desc="Add old train replay", unit="image"):
        box_count = add_old_sample(old_root, label_path, mix_root, "train", "old")
        if box_count:
            counts["images"]["train"] += 1
            counts["boxes"]["train"] += box_count

    old_val_labels = sorted((old_root / "labels" / "val").glob("*.txt"))
    for label_path in tqdm(old_val_labels, desc="Add old val guardrail", unit="image"):
        box_count = add_old_sample(old_root, label_path, mix_root, "val", "oldval")
        if box_count:
            counts["images"]["val"] += 1
            counts["boxes"]["val"] += box_count

    data_yaml = {
        "path": str(mix_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(names),
        "names": names,
    }
    (mix_root / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))
    summary = {
        "dataset_dir": str(mix_root.resolve()),
        "replay_count_requested": replay_count,
        "images": dict(counts["images"]),
        "boxes": dict(counts["boxes"]),
    }
    (mix_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    args = parse_args()
    names = read_names(Path(args.class_yaml))
    source_run = Path(args.source_run).resolve()
    out_run = Path(args.out_run).resolve()
    old_root = Path(args.old_data).resolve()

    filtered = top1_filter(source_run, out_run, names, args.val_fraction)
    mix = build_mix(out_run, old_root, names, args.replay_count, args.seed)
    print(json.dumps({"filtered": filtered, "mix": mix}, indent=2))


if __name__ == "__main__":
    main()
