#!/usr/bin/env python3
"""Render multi-camera auto-label JSON outputs as one review MP4."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import queue
import shutil
from pathlib import Path
from typing import Any

import cv2
from tqdm import tqdm


DEFAULT_SOURCE = Path("/fs/scratch/PAS2119/year_5_data/data_may/05_20_perception_log_run_morning")
DEFAULT_RUN_NAME = "autolabel_yolo_gdino_yoloworld_siglip2"
CAMERAS = ("blackfly_0", "blackfly_1", "blackfly_2")
VIEW_ORDER = (("LEFT blackfly_2", "blackfly_2"), ("FRONT blackfly_0", "blackfly_0"), ("RIGHT blackfly_1", "blackfly_1"))
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CLASS_COLORS = [
    (30, 220, 90),
    (50, 140, 255),
    (255, 180, 45),
    (255, 90, 90),
    (190, 90, 255),
    (70, 210, 210),
    (255, 80, 180),
    (150, 220, 40),
    (80, 120, 255),
    (255, 215, 70),
    (70, 170, 255),
    (180, 180, 180),
    (50, 220, 140),
    (220, 120, 40),
    (170, 120, 255),
    (120, 200, 255),
    (40, 180, 90),
    (230, 80, 70),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(DEFAULT_SOURCE), help="Directory containing blackfly_0/1/2.")
    parser.add_argument("--run", default="", help=f"Auto-label run dir. Default: SOURCE/{DEFAULT_RUN_NAME}.")
    parser.add_argument("--output", default="", help="Output MP4. Default: RUN/multiview_autolabel_review.mp4.")
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--tile-width", type=int, default=1224, help="Per-camera tile width. Use 0 for source width.")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1, help="Render every Nth synchronized frame.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel shard render workers.")
    parser.add_argument("--keep-shards", action="store_true")
    return parser.parse_args()


def sort_key(path_or_stem: Path | str) -> tuple[int, Any]:
    stem = path_or_stem.stem if isinstance(path_or_stem, Path) else path_or_stem
    try:
        return 0, int(stem)
    except ValueError:
        return 1, stem


def list_image_map(directory: Path) -> dict[str, Path]:
    return {
        path.stem: path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    }


def load_json(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle).get("detections", [])


def even(value: int) -> int:
    return value if value % 2 == 0 else value - 1


def geometry(first_image: Path, tile_width: int) -> tuple[int, int, int, int]:
    frame = cv2.imread(str(first_image))
    if frame is None:
        raise RuntimeError(f"Could not read first image: {first_image}")
    src_h, src_w = frame.shape[:2]
    tile_w = src_w if tile_width <= 0 else min(tile_width, src_w)
    tile_h = round(src_h * (tile_w / float(src_w)))
    tile_w, tile_h = even(tile_w), even(tile_h)
    return tile_w, tile_h, tile_w * 3, tile_h


def draw_box(frame, det: dict[str, Any], sx: float, sy: float) -> None:
    x1, y1, x2, y2 = det["box_xyxy"]
    x1, x2 = round(x1 * sx), round(x2 * sx)
    y1, y2 = round(y1 * sy), round(y2 * sy)
    cls_id = int(det.get("class_id", 0))
    color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
    cls_name = det.get("class_name", "object")
    det_name = det.get("detector_class_name")
    clf_score = det.get("classifier_score")
    suffix = f" S:{float(clf_score):.2f}" if clf_score is not None else ""
    label = f"{cls_name} {float(det.get('score', 0.0)):.2f}{suffix}"
    if det_name and det_name != cls_name:
        label = f"{det_name}->{label}"

    thickness = max(2, round(frame.shape[1] / 700))
    font_scale = max(0.5, frame.shape[1] / 2200)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    text_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    text_w, text_h = text_size
    label_x1 = max(0, min(x1, frame.shape[1] - text_w - 9))
    label_y1 = max(0, y1 - text_h - baseline - 7)
    label_y2 = label_y1 + text_h + baseline + 7
    cv2.rectangle(frame, (label_x1, label_y1), (label_x1 + text_w + 9, label_y2), color, -1)
    cv2.putText(
        frame,
        label,
        (label_x1 + 4, label_y2 - baseline - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (10, 10, 10),
        thickness,
        cv2.LINE_AA,
    )


def draw_view_label(frame, label: str, count: int) -> None:
    text = f"{label} | boxes {count}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.65, frame.shape[1] / 1800)
    thickness = max(2, round(frame.shape[1] / 700))
    text_size, baseline = cv2.getTextSize(text, font, font_scale, thickness)
    text_w, text_h = text_size
    cv2.rectangle(frame, (10, 10), (text_w + 28, text_h + baseline + 22), (0, 0, 0), -1)
    cv2.putText(frame, text, (18, text_h + 17), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)


def chunks(items: list[str], n_chunks: int) -> list[list[str]]:
    chunk_size = math.ceil(len(items) / float(n_chunks))
    return [items[start : start + chunk_size] for start in range(0, len(items), chunk_size)]


def render_shard(
    shard_id: int,
    stems: list[str],
    source: Path,
    run_dir: Path,
    shard_path: Path,
    tile_w: int,
    tile_h: int,
    out_w: int,
    out_h: int,
    fps: float,
    progress_queue=None,
    progress_step: int = 10,
) -> dict[str, Any]:
    image_maps = {camera: list_image_map(source / camera) for camera in CAMERAS}
    writer = cv2.VideoWriter(str(shard_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open shard writer: {shard_path}")

    total_boxes = 0
    pending_progress = 0
    for idx, stem in enumerate(stems, start=1):
        tiles = []
        for view_label, camera in VIEW_ORDER:
            image_path = image_maps[camera][stem]
            frame = cv2.imread(str(image_path))
            if frame is None:
                raise RuntimeError(f"Could not read image: {image_path}")
            src_h, src_w = frame.shape[:2]
            tile = cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            detections = load_json(run_dir / "json" / camera / f"{stem}.json")
            for det in detections:
                draw_box(tile, det, tile_w / float(src_w), tile_h / float(src_h))
            draw_view_label(tile, view_label, len(detections))
            total_boxes += len(detections)
            tiles.append(tile)
        writer.write(cv2.hconcat(tiles))
        pending_progress += 1
        if progress_queue is not None and pending_progress >= progress_step:
            progress_queue.put(pending_progress)
            pending_progress = 0
    if progress_queue is not None and pending_progress:
        progress_queue.put(pending_progress)

    writer.release()
    return {"shard": shard_id, "frames": len(stems), "boxes": total_boxes, "path": str(shard_path)}


def concat_shards(shard_paths: list[Path], output: Path, fps: float, size: tuple[int, int]) -> int:
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open final writer: {output}")

    total = 0
    for shard_path in shard_paths:
        cap = cv2.VideoCapture(str(shard_path))
        if not cap.isOpened():
            writer.release()
            raise RuntimeError(f"Could not read shard: {shard_path}")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if (frame.shape[1], frame.shape[0]) != size:
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            writer.write(frame)
            total += 1
        cap.release()

    writer.release()
    return total


def main() -> None:
    args = parse_args()
    source = Path(args.source).resolve()
    run_dir = Path(args.run).resolve() if args.run else source / DEFAULT_RUN_NAME
    output = Path(args.output).resolve() if args.output else run_dir / "multiview_autolabel_review.mp4"
    image_maps = {camera: list_image_map(source / camera) for camera in CAMERAS}
    common = sorted(set.intersection(*(set(image_maps[camera]) for camera in CAMERAS)), key=sort_key)
    if args.stride > 1:
        common = common[:: args.stride]
    if args.max_frames > 0:
        common = common[: args.max_frames]
    if not common:
        raise RuntimeError("No synchronized frames found")

    tile_w, tile_h, out_w, out_h = geometry(image_maps["blackfly_0"][common[0]], args.tile_width)
    output.parent.mkdir(parents=True, exist_ok=True)

    worker_count = max(1, min(args.workers, len(common)))
    stem_chunks = chunks(common, worker_count)
    temp_dir = output.parent / f".{output.stem}_shards"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)
    shard_paths = [temp_dir / f"shard_{idx:02d}.mp4" for idx in range(len(stem_chunks))]

    manager = mp.Manager()
    progress_queue = manager.Queue()
    tasks = [
        (idx, stem_chunks[idx], source, run_dir, shard_paths[idx], tile_w, tile_h, out_w, out_h, args.fps, progress_queue, 10)
        for idx in range(len(stem_chunks))
    ]
    print(
        f"Rendering {len(common)} frames with {len(tasks)} workers to {output} "
        f"({out_w}x{out_h}@{args.fps:g})",
        flush=True,
    )
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=len(tasks)) as pool:
        async_results = [pool.apply_async(render_shard, task) for task in tasks]
        with tqdm(total=len(common), desc="Render multiview labels", unit="frame") as progress:
            completed = 0
            while completed < len(async_results):
                try:
                    progress.update(progress_queue.get(timeout=1.0))
                except queue.Empty:
                    pass
                completed = 0
                for result in async_results:
                    if result.ready():
                        completed += 1
                        if not result.successful():
                            result.get()
        results = [result.get() for result in async_results]

    total_boxes = sum(item["boxes"] for item in results)
    final_frames = concat_shards(shard_paths, output, args.fps, (out_w, out_h))
    if not args.keep_shards:
        shutil.rmtree(temp_dir)
    print(f"Wrote {output}")
    print(f"frames={final_frames} boxes={total_boxes} fps={args.fps} size={out_w}x{out_h}")


if __name__ == "__main__":
    main()
