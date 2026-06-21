#!/usr/bin/env python3
"""
Evaluate co-training inference results on real val frames.

Compares predicted labels vs ground-truth labels for all real_* frames
in the val split. Reports precision, recall, F1, and per-distance bucket stats.

Usage:
    python tools/process_tools/eval_cotrain_real_val.py \
        --pred_dir  output/predictions/cotrain_e80/cotrain_real_val/pred_labels \
        --gt_dir    /users/PAS2119/integin1212/carla_mcity/dataset_cotrain_v4_real/labels \
        --val_list  /users/PAS2119/integin1212/carla_mcity/dataset_cotrain_v4_real/ImageSets/val.txt \
        --iou_thresh 0.3
"""

import argparse
import math
from pathlib import Path


def parse_labels(txt_path: Path, is_pred: bool = False):
    """
    GT format (8 fields):   name h w l x y z yaw
    Pred format (9 fields): name score x y z w l h yaw
    """
    boxes = []
    if not txt_path.exists():
        return boxes
    for line in txt_path.read_text().splitlines():
        p = line.strip().split()
        if is_pred:
            if len(p) < 9:
                continue
            name  = p[0]
            score = float(p[1])
            x, y, z = float(p[2]), float(p[3]), float(p[4])
            w, l, h  = float(p[5]), float(p[6]), float(p[7])
            yaw   = float(p[8])
        else:
            if len(p) < 8:
                continue
            name  = p[0]
            score = 1.0
            h, w, l = float(p[1]), float(p[2]), float(p[3])
            x, y, z = float(p[4]), float(p[5]), float(p[6])
            yaw   = float(p[7])
        boxes.append({"name": name, "score": score,
                      "h": h, "w": w, "l": l,
                      "x": x, "y": y, "z": z, "yaw": yaw})
    return boxes


def box_iou_bev(a, b):
    """Approximate 2D BEV IoU treating boxes as axis-aligned rectangles."""
    def corners(box):
        cx, cy = box["x"], box["y"]
        half_l, half_w = box["l"] / 2, box["w"] / 2
        return (cx - half_l, cy - half_w, cx + half_l, cy + half_w)

    ax0, ay0, ax1, ay1 = corners(a)
    bx0, by0, bx1, by1 = corners(b)
    ix0 = max(ax0, bx0); iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1); iy1 = min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = (ax1 - ax0) * (ay1 - ay0)
    area_b = (bx1 - bx0) * (by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def dist_bucket(x, y):
    d = math.hypot(x, y)
    if d < 10:   return "0-10m"
    if d < 20:   return "10-20m"
    if d < 30:   return "20-30m"
    if d < 50:   return "30-50m"
    return "50m+"


def evaluate(pred_dir: Path, gt_dir: Path, val_list: Path,
             iou_thresh: float, score_thresh: float):
    frame_ids = [l.strip() for l in val_list.read_text().splitlines() if l.strip()]

    tp_total = fp_total = fn_total = 0
    bucket_stats = {}  # {bucket: [tp, fp, fn]}
    for b in ["0-10m", "10-20m", "20-30m", "30-50m", "50m+"]:
        bucket_stats[b] = [0, 0, 0]

    missed_frames = []
    frames_with_preds = 0

    for fid in frame_ids:
        pred_path = pred_dir / f"{fid}.txt"
        gt_path   = gt_dir   / f"{fid}.txt"

        preds = parse_labels(pred_path, is_pred=True)
        gts   = parse_labels(gt_path,   is_pred=False)

        gt_barrels   = [g for g in gts   if g["name"] == "Barrel"]
        pred_barrels = [p for p in preds if p["name"] == "Barrel"
                        and p["score"] >= score_thresh]

        if pred_barrels:
            frames_with_preds += 1

        matched_gt = [False] * len(gt_barrels)
        tp = fp = 0
        for pred in pred_barrels:
            best_iou, best_j = 0.0, -1
            for j, gt in enumerate(gt_barrels):
                if matched_gt[j]:
                    continue
                iou = box_iou_bev(pred, gt)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_iou >= iou_thresh:
                matched_gt[best_j] = True
                tp += 1
                b = dist_bucket(gt_barrels[best_j]["x"], gt_barrels[best_j]["y"])
                bucket_stats[b][0] += 1
            else:
                fp += 1
                b = dist_bucket(pred["x"], pred["y"])
                bucket_stats[b][1] += 1

        fn = sum(1 for m in matched_gt if not m)
        for j, gt in enumerate(gt_barrels):
            if not matched_gt[j]:
                b = dist_bucket(gt["x"], gt["y"])
                bucket_stats[b][2] += 1

        tp_total += tp
        fp_total += fp
        fn_total += fn
        if fn > 0:
            missed_frames.append((fid, fn, len(gt_barrels), tp))

    total_pred = tp_total + fp_total
    total_gt   = tp_total + fn_total
    precision  = tp_total / total_pred if total_pred > 0 else 0.0
    recall     = tp_total / total_gt   if total_gt   > 0 else 0.0
    f1         = (2 * precision * recall / (precision + recall)
                  if (precision + recall) > 0 else 0.0)

    return {
        "frames": len(frame_ids),
        "frames_with_preds": frames_with_preds,
        "tp": tp_total, "fp": fp_total, "fn": fn_total,
        "precision": precision, "recall": recall, "f1": f1,
        "bucket_stats": bucket_stats,
        "missed_frames": missed_frames,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir",    required=True)
    parser.add_argument("--gt_dir",      required=True)
    parser.add_argument("--val_list",    required=True)
    parser.add_argument("--iou_thresh",  type=float, default=0.3)
    parser.add_argument("--score_thresh",type=float, default=0.0)
    args = parser.parse_args()

    res = evaluate(
        pred_dir    = Path(args.pred_dir),
        gt_dir      = Path(args.gt_dir),
        val_list    = Path(args.val_list),
        iou_thresh  = args.iou_thresh,
        score_thresh= args.score_thresh,
    )

    print("=" * 62)
    print("  Co-Training Evaluation — Real Val Set")
    print("=" * 62)
    print(f"  Frames evaluated  : {res['frames']}")
    print(f"  Frames w/ any pred: {res['frames_with_preds']}")
    print(f"  IoU threshold     : {args.iou_thresh}")
    print()
    print(f"  TP: {res['tp']:5d}   FP: {res['fp']:5d}   FN: {res['fn']:5d}")
    print(f"  Precision : {res['precision']:.4f}")
    print(f"  Recall    : {res['recall']:.4f}")
    print(f"  F1        : {res['f1']:.4f}")
    print()
    print("  ── Per-Distance Bucket ──────────────────────────────")
    print(f"  {'Bucket':<10}  {'TP':>6}  {'FP':>6}  {'FN':>6}  {'Recall':>8}  {'Prec':>8}")
    for bkt, (tp, fp, fn) in res["bucket_stats"].items():
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        prc = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        print(f"  {bkt:<10}  {tp:>6}  {fp:>6}  {fn:>6}  {rec:>8.4f}  {prc:>8.4f}")
    print()
    if res["missed_frames"]:
        print(f"  Frames with missed GT barrels (top 10):")
        for fid, fn, total_gt, tp in sorted(res["missed_frames"],
                                            key=lambda x: -x[1])[:10]:
            print(f"    {fid}  fn={fn}/{total_gt}  tp={tp}")
    print("=" * 62)


if __name__ == "__main__":
    main()
