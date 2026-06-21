#!/usr/bin/env python3
"""Render accepted pseudo-labels over a frame directory as an MP4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from tqdm import tqdm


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
    parser = argparse.ArgumentParser(description="Render auto-label boxes to an MP4.")
    parser.add_argument("--run", required=True, help="Auto-label run directory containing summary.json/raw/accepted.jsonl.")
    parser.add_argument("--frames", default="", help="Override frame directory. Defaults to summary.json frames_dir.")
    parser.add_argument("--output", default="", help="Output MP4 path.")
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--max-width", type=int, default=1280, help="Downscale output video width. Use 0 for original size.")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame limit.")
    parser.add_argument("--hide-empty", action="store_true", help="Skip frames with no accepted boxes.")
    return parser.parse_args()


def list_images(frames_dir: Path) -> list[Path]:
    return sorted(p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def load_detections(path: Path) -> dict[str, list[dict]]:
    detections: dict[str, list[dict]] = {}
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            detections[row["image"]] = row.get("detections", [])
    return detections


def scaled_size(width: int, height: int, max_width: int) -> tuple[int, int, float]:
    if max_width <= 0 or width <= max_width:
        return width, height, 1.0
    scale = max_width / float(width)
    return max_width, round(height * scale), scale


def draw_box(frame, det: dict, scale: float) -> None:
    x1, y1, x2, y2 = [round(v * scale) for v in det["box_xyxy"]]
    cls_id = int(det.get("class_id", 0))
    color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
    label = f'{det.get("class_name", "object")} {float(det.get("score", 0.0)):.2f}'

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    text_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    text_w, text_h = text_size
    y0 = max(0, y1 - text_h - baseline - 6)
    y1_text = y0 + text_h + baseline + 6
    x1_text = max(0, x1)
    x2_text = min(frame.shape[1] - 1, x1_text + text_w + 8)
    cv2.rectangle(frame, (x1_text, y0), (x2_text, y1_text), color, -1)
    cv2.putText(
        frame,
        label,
        (x1_text + 4, y1_text - baseline - 3),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (10, 10, 10),
        2,
        cv2.LINE_AA,
    )


def draw_status(frame, frame_name: str, det_count: int) -> None:
    label = f"{frame_name} | boxes: {det_count}"
    cv2.rectangle(frame, (8, 8), (310, 38), (20, 20, 20), -1)
    cv2.putText(frame, label, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2, cv2.LINE_AA)


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run).resolve()
    summary = json.loads((run_dir / "summary.json").read_text())
    frames_dir = Path(args.frames).resolve() if args.frames else Path(summary["frames_dir"]).resolve()
    output = Path(args.output).resolve() if args.output else run_dir / f"{run_dir.name}_labels.mp4"
    detections = load_detections(run_dir / "raw" / "accepted.jsonl")

    image_paths = list_images(frames_dir)
    if args.hide_empty:
        image_paths = [p for p in image_paths if detections.get(p.name)]
    if args.max_frames > 0:
        image_paths = image_paths[: args.max_frames]
    if not image_paths:
        raise RuntimeError(f"No frames to render from {frames_dir}")

    first = cv2.imread(str(image_paths[0]))
    if first is None:
        raise RuntimeError(f"Could not read {image_paths[0]}")
    height, width = first.shape[:2]
    out_w, out_h, scale = scaled_size(width, height, args.max_width)

    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer: {output}")

    total_boxes = 0
    for image_path in tqdm(image_paths, desc="Render label video", unit="frame"):
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue
        if scale != 1.0:
            frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
        frame_dets = detections.get(image_path.name, [])
        for det in frame_dets:
            draw_box(frame, det, scale)
        draw_status(frame, image_path.name, len(frame_dets))
        total_boxes += len(frame_dets)
        writer.write(frame)

    writer.release()
    print(f"Wrote {output}")
    print(f"frames={len(image_paths)} boxes={total_boxes} fps={args.fps} size={out_w}x{out_h}")


if __name__ == "__main__":
    main()
