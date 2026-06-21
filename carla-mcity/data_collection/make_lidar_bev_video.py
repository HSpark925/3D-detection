#!/usr/bin/env python3
"""
Create a top-down LiDAR BEV video/frames from the dataset collector output.

This script intentionally only requires numpy. It writes PPM frames directly, so
it works on minimal OSC Python environments. Use ffmpeg to convert frames to mp4.
"""

import argparse
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np


CLASS_COLORS = {
    "Car": (255, 90, 70),
    "Pedestrian": (80, 220, 120),
    "Barrel": (255, 210, 60),
}


def mkdir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def read_lidar_bin(path):
    points = np.fromfile(str(path), dtype=np.float32)
    if points.size % 4 != 0:
        raise ValueError(f"Invalid LiDAR bin size: {path}")
    return points.reshape((-1, 4))


def read_labels(path):
    labels = []
    if not path.exists():
        return labels
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 8:
                continue
            cls = parts[0]
            try:
                h, w, l, x, y, z, yaw = [float(v) for v in parts[1:]]
            except ValueError:
                continue
            labels.append((cls, h, w, l, x, y, z, yaw))
    return labels


def world_to_pixel(x, y, x_min, y_min, resolution, height):
    px = int(round((x - x_min) / resolution))
    py = height - 1 - int(round((y - y_min) / resolution))
    return px, py


def draw_point_cloud(image, points, x_range, y_range, resolution):
    h, w, _ = image.shape
    x_min, x_max = x_range
    y_min, y_max = y_range

    mask = (
        (points[:, 0] >= x_min)
        & (points[:, 0] <= x_max)
        & (points[:, 1] >= y_min)
        & (points[:, 1] <= y_max)
    )
    pts = points[mask]
    if pts.size == 0:
        return

    px = np.round((pts[:, 0] - x_min) / resolution).astype(np.int32)
    py = h - 1 - np.round((pts[:, 1] - y_min) / resolution).astype(np.int32)
    valid = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    px = px[valid]
    py = py[valid]
    z = pts[:, 2][valid]
    intensity = pts[:, 3][valid]

    z_norm = np.clip((z + 3.0) / 6.0, 0.0, 1.0)
    i_norm = np.clip(intensity, 0.0, 1.0)
    brightness = np.maximum((z_norm * 180 + 35).astype(np.uint8), (i_norm * 220).astype(np.uint8))

    image[py, px, 0] = brightness
    image[py, px, 1] = brightness
    image[py, px, 2] = brightness


def draw_line(image, x0, y0, x1, y1, color):
    h, w, _ = image.shape
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy

    x, y = x0, y0
    while True:
        if 0 <= x < w and 0 <= y < h:
            image[y, x] = color
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy


def draw_box(image, label, x_range, y_range, resolution):
    cls, _h, box_w, box_l, x, y, _z, yaw = label
    color = CLASS_COLORS.get(cls, (120, 180, 255))

    half_l = box_l / 2.0
    half_w = box_w / 2.0
    corners = np.array(
        [
            [half_l, half_w],
            [half_l, -half_w],
            [-half_l, -half_w],
            [-half_l, half_w],
        ],
        dtype=np.float32,
    )
    rot = np.array(
        [
            [math.cos(yaw), -math.sin(yaw)],
            [math.sin(yaw), math.cos(yaw)],
        ],
        dtype=np.float32,
    )
    corners = corners @ rot.T
    corners[:, 0] += x
    corners[:, 1] += y

    x_min, _x_max = x_range
    y_min, _y_max = y_range
    h = image.shape[0]
    pixels = [world_to_pixel(cx, cy, x_min, y_min, resolution, h) for cx, cy in corners]

    for i in range(4):
        x0, y0 = pixels[i]
        x1, y1 = pixels[(i + 1) % 4]
        draw_line(image, x0, y0, x1, y1, color)

    # Heading line from center to front edge.
    cx, cy = world_to_pixel(x, y, x_min, y_min, resolution, h)
    front_x = x + math.cos(yaw) * half_l
    front_y = y + math.sin(yaw) * half_l
    fx, fy = world_to_pixel(front_x, front_y, x_min, y_min, resolution, h)
    draw_line(image, cx, cy, fx, fy, color)


def write_ppm(path, image):
    h, w, _ = image.shape
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode("ascii"))
        f.write(image.astype(np.uint8).tobytes())


def make_frame(bin_path, label_path, out_path, x_range, y_range, resolution):
    width = int(round((x_range[1] - x_range[0]) / resolution)) + 1
    height = int(round((y_range[1] - y_range[0]) / resolution)) + 1
    image = np.zeros((height, width, 3), dtype=np.uint8)

    points = read_lidar_bin(bin_path)
    draw_point_cloud(image, points, x_range, y_range, resolution)

    for label in read_labels(label_path):
        draw_box(image, label, x_range, y_range, resolution)

    write_ppm(out_path, image)


def run_ffmpeg(frames_dir, output_video, fps):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print("ffmpeg not found. Run: module load ffmpeg/6.1.2")
        return False

    encoders = subprocess.check_output(
        [ffmpeg, "-hide_banner", "-encoders"],
        stderr=subprocess.STDOUT,
        text=True,
    )

    candidates = [
        ("libx264", ["-c:v", "libx264", "-pix_fmt", "yuv420p"]),
        ("mpeg4", ["-c:v", "mpeg4", "-q:v", "4", "-pix_fmt", "yuv420p"]),
        ("mjpeg", ["-c:v", "mjpeg", "-q:v", "4"]),
    ]

    selected = None
    for encoder, args in candidates:
        if f" {encoder} " in encoders:
            selected = (encoder, args)
            break

    if selected is None:
        print("No suitable ffmpeg encoder found. Keeping PPM frames only.")
        return False

    encoder, encoder_args = selected
    print(f"Using ffmpeg encoder: {encoder}")

    cmd = [
        ffmpeg,
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(frames_dir / "%06d.ppm"),
    ] + encoder_args + [str(output_video)]

    try:
        subprocess.check_call(cmd)
    except subprocess.CalledProcessError:
        print("ffmpeg failed. Keeping generated PPM frames.")
        return False

    return True


def parse_range(value):
    parts = [float(v.strip()) for v in value.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Range must be min,max")
    return parts[0], parts[1]


def main():
    parser = argparse.ArgumentParser(description="Make BEV LiDAR video frames/video.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--video", default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--frames", type=int, default=500)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--resolution", type=float, default=0.15)
    parser.add_argument("--x-range", type=parse_range, default=(-60.0, 60.0))
    parser.add_argument("--y-range", type=parse_range, default=(-60.0, 60.0))
    parser.add_argument("--skip-ffmpeg", action="store_true")
    args = parser.parse_args()

    dataset = Path(args.dataset)
    velodyne_dir = dataset / "velodyne"
    label_dir = dataset / "labels"
    frames_dir = Path(args.out) if args.out else dataset / "bev_frames"
    video_path = Path(args.video) if args.video else dataset / "lidar_bev.mp4"
    mkdir(frames_dir)

    written = 0
    frame_id = args.start
    while written < args.frames:
        bin_path = velodyne_dir / f"{frame_id:06d}.bin"
        label_path = label_dir / f"{frame_id:06d}.txt"
        if not bin_path.exists():
            print(f"Stopping: missing {bin_path}")
            break

        out_path = frames_dir / f"{written:06d}.ppm"
        make_frame(bin_path, label_path, out_path, args.x_range, args.y_range, args.resolution)
        written += 1
        frame_id += args.stride

        if written % 100 == 0:
            print(f"Wrote {written} frames")

    print(f"Wrote {written} BEV frames to {frames_dir}")

    if written > 0 and not args.skip_ffmpeg:
        if run_ffmpeg(frames_dir, video_path, args.fps):
            print(f"Wrote video: {video_path}")


if __name__ == "__main__":
    main()
