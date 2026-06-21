#!/usr/bin/env python3
"""
Validate competition submission before upload.

Checks:
  1. All required frames have a prediction file
  2. No missing or extra files
  3. Each file parses correctly (format check)
  4. Score range [0,1], bbox dimensions positive
  5. Summary statistics

Usage:
  python validate_benchmark_predictions.py \
      --pred_dir  local_inference_check/benchmark_xxx/submission \
      --frame_list /fs/scratch/PAS2119/year_5_data/benchmark/data/val.txt \
      --report    local_inference_check/benchmark_xxx/validation_report.txt
"""
import argparse
import sys
from pathlib import Path
from collections import defaultdict


EXPECTED_COLS = 9   # cid score x y z l w h yaw  (placeholder — update if format changes)
VALID_CLASS_IDS = {0, 1, 2}   # Car, Pedestrian, Barrel — update when mapping confirmed


def parse_pred_file(path: Path):
    errors = []
    detections = []
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != EXPECTED_COLS:
            errors.append(f"  line {lineno}: expected {EXPECTED_COLS} cols, got {len(parts)}: {line[:60]}")
            continue
        try:
            cid   = int(parts[0])
            score = float(parts[1])
            vals  = [float(v) for v in parts[2:]]
            x, y, z, l, w, h, yaw = vals
        except ValueError as e:
            errors.append(f"  line {lineno}: parse error — {e}")
            continue

        if cid not in VALID_CLASS_IDS:
            errors.append(f"  line {lineno}: unknown class_id {cid}")
        if not (0.0 <= score <= 1.0):
            errors.append(f"  line {lineno}: score out of range {score:.4f}")
        if l <= 0 or w <= 0 or h <= 0:
            errors.append(f"  line {lineno}: non-positive dimension l={l} w={w} h={h}")

        detections.append({'cid': cid, 'score': score})

    return detections, errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir",   required=True)
    parser.add_argument("--frame_list", required=True)
    parser.add_argument("--report",     default=None)
    args = parser.parse_args()

    pred_dir   = Path(args.pred_dir)
    frame_list = Path(args.frame_list)

    required_frames = set(frame_list.read_text().strip().splitlines())
    pred_files      = {p.stem: p for p in pred_dir.glob("*.txt")}

    missing  = required_frames - set(pred_files.keys())
    extra    = set(pred_files.keys()) - required_frames

    lines = []
    lines.append("=" * 60)
    lines.append("  McCity Benchmark Submission Validation Report")
    lines.append("=" * 60)
    lines.append(f"  Pred dir   : {pred_dir}")
    lines.append(f"  Frame list : {frame_list}")
    lines.append(f"  Required   : {len(required_frames)} frames")
    lines.append(f"  Present    : {len(pred_files)} files")
    lines.append(f"  Missing    : {len(missing)}")
    lines.append(f"  Extra      : {len(extra)}")
    lines.append("")

    # Per-file validation
    all_errors = []
    det_count_by_class = defaultdict(int)
    total_dets = 0
    frames_with_dets = 0
    format_errors = 0

    for fid, path in sorted(pred_files.items()):
        if fid not in required_frames:
            continue
        dets, errors = parse_pred_file(path)
        if errors:
            all_errors.append((fid, errors))
            format_errors += 1
        if dets:
            frames_with_dets += 1
            for d in dets:
                det_count_by_class[d['cid']] += 1
                total_dets += 1

    # Detection stats
    lines.append("Detection Statistics:")
    lines.append(f"  Frames with detections : {frames_with_dets} / {len(required_frames)}"
                 f"  ({100*frames_with_dets/max(len(required_frames),1):.1f}%)")
    lines.append(f"  Total detections       : {total_dets}")
    lines.append(f"  Avg per frame          : {total_dets/max(len(required_frames),1):.2f}")
    lines.append("")
    lines.append("  By class:")
    CLASS_NAMES = {0: 'Car', 1: 'Pedestrian', 2: 'Barrel'}
    for cid, name in CLASS_NAMES.items():
        lines.append(f"    class {cid} ({name:12s}): {det_count_by_class[cid]:6d}")
    lines.append("")

    # Issues
    ok = True
    if missing:
        ok = False
        lines.append(f"MISSING FILES ({len(missing)}):")
        for fid in sorted(missing)[:20]:
            lines.append(f"  {fid}")
        if len(missing) > 20:
            lines.append(f"  ... and {len(missing)-20} more")
        lines.append("")

    if extra:
        lines.append(f"EXTRA FILES ({len(extra)}) [not in frame_list — OK to ignore]:")
        for fid in sorted(extra)[:5]:
            lines.append(f"  {fid}")
        lines.append("")

    if all_errors:
        ok = False
        lines.append(f"FORMAT ERRORS ({format_errors} files):")
        for fid, errs in all_errors[:10]:
            lines.append(f"  {fid}:")
            for e in errs[:3]:
                lines.append(f"    {e}")
        lines.append("")

    lines.append("=" * 60)
    if ok and not missing and not all_errors:
        lines.append("  STATUS: ✅ READY TO SUBMIT")
    else:
        lines.append("  STATUS: ❌ ISSUES FOUND — fix before submitting")
    lines.append("")
    lines.append("  ⚠️  NOTE: submission format is a PLACEHOLDER.")
    lines.append("     Confirm bbox_3d format with competition organizers")
    lines.append("     before final submission.")
    lines.append("=" * 60)

    report = "\n".join(lines)
    print(report)

    if args.report:
        Path(args.report).write_text(report)
        print(f"\nReport saved: {args.report}")

    sys.exit(0 if (ok and not missing) else 1)


if __name__ == "__main__":
    main()
