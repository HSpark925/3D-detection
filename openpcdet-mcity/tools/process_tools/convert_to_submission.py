#!/usr/bin/env python3
"""
Convert OpenPCDet inference output → competition submission format.

# ============================================================
# SUBMISSION FORMAT: TO BE CONFIRMED WITH COMPETITION ORGANIZERS
# ============================================================
#
# Currently outputs our internal format as a placeholder:
#   class_name  score  x  y  z  l  w  h  yaw
#
# When the official bbox_3d format is confirmed, update
# `convert_single_file()` to produce the correct format.
#
# Known from bbox_2d: YOLO-style (class_id cx cy w h normalized)
# Likely bbox_3d candidates:
#   A) KITTI:   name trunc occ alpha x1 y1 x2 y2 h w l tx ty tz ry score
#   B) Custom:  class_id x y z l w h yaw score  (sensor frame)
#   C) Custom:  class_id x y z l w h yaw score  (world frame via GPS)
#
# CLASS ID MAPPING (from bbox_2d, 9 classes observed, IDs 0-8):
#   Confirm exact mapping with competition spec.
#   Our model predicts: Car, Pedestrian, Barrel
# ============================================================

import argparse
from pathlib import Path

# Update this mapping when competition class IDs are confirmed
CLASS_NAME_TO_ID = {
    'Car':        0,   # PLACEHOLDER — confirm with competition
    'Pedestrian': 1,   # PLACEHOLDER
    'Barrel':     2,   # PLACEHOLDER
}


def convert_single_file(pred_lines):  # list[str] -> list[str]
    """
    Convert one frame's predictions from internal format to submission format.

    Internal format (from infer_custom.py txt output):
      class_name  score  x  y  z  l  w  h  yaw

    Submission format: UPDATE THIS FUNCTION when format is confirmed.
    Currently passes through as-is with class_id substitution.
    """
    out = []
    for line in pred_lines:
        parts = line.strip().split()
        if len(parts) < 9:
            continue
        name  = parts[0]
        score = float(parts[1])
        x, y, z, l, w, h, yaw = [float(v) for v in parts[2:9]]
        cid = CLASS_NAME_TO_ID.get(name, -1)
        if cid < 0:
            continue

        # ── PLACEHOLDER FORMAT ────────────────────────────────
        # Replace this line with the confirmed submission format.
        # Example KITTI-style: name -1 -1 -10 0 0 0 0 h w l x y z yaw score
        out_line = f"{cid} {score:.4f} {x:.4f} {y:.4f} {z:.4f} {l:.4f} {w:.4f} {h:.4f} {yaw:.6f}"
        # ─────────────────────────────────────────────────────
        out.append(out_line)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir",   required=True, help="infer_custom.py txt/ output dir")
    parser.add_argument("--out_dir",    required=True, help="submission output dir")
    parser.add_argument("--frame_list", default="",    help="optional frame list for empty-frame handling")
    args = parser.parse_args()

    pred_dir = Path(args.pred_dir)
    out_dir  = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect all predicted frames
    pred_files = sorted(pred_dir.glob("*.txt"))
    converted = 0
    empty = 0

    for pred_path in pred_files:
        lines = pred_path.read_text().strip().splitlines()
        out_lines = convert_single_file([l for l in lines if l.strip()])
        out_path = out_dir / pred_path.name
        out_path.write_text("\n".join(out_lines) + ("\n" if out_lines else ""))
        if out_lines:
            converted += 1
        else:
            empty += 1

    # If frame_list provided, create empty files for frames with no detections
    if args.frame_list and Path(args.frame_list).exists():
        required = set(Path(args.frame_list).read_text().strip().splitlines())
        present  = {p.stem for p in out_dir.glob("*.txt")}
        missing  = required - present
        for fid in missing:
            (out_dir / f"{fid}.txt").write_text("")
        print(f"[convert] {converted} with detections, {empty} empty, {len(missing)} filled from frame_list")
    else:
        print(f"[convert] {converted} with detections, {empty} empty (no frame_list provided)")

    print(f"[convert] Output: {out_dir}  ({len(list(out_dir.glob('*.txt')))} files)")
    print()
    print("  ⚠️  SUBMISSION FORMAT IS A PLACEHOLDER.")
    print("     Update convert_single_file() in this script when the")
    print("     official bbox_3d format is confirmed by the competition.")


if __name__ == "__main__":
    main()
