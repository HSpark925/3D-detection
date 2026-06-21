"""
Step 0: Validate coordinate frame alignment BEFORE processing all frames.

Run this first. It will:
1. Load one known frame
2. Project all barrels into it
3. Count points in each barrel box
4. Save a BEV visualization for visual inspection
5. Fail loudly if alignment looks wrong

Usage:
    python 00_validate.py --frame_id 000100
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from utils.transform_utils import load_poses, global_barrel_to_lidar_frame
from utils.scoring_utils import score_barrel
from utils.pcd_utils import read_pcd


def visualize_bev(points, barrels_lidar, frame_id, out_path):
    try:
        import cv2
    except ImportError:
        print("[WARN] cv2 not found, skipping visualization")
        return

    canvas = np.full((800, 800, 3), 255, dtype=np.uint8)
    x_range = (-40, 40)
    y_range = (-40, 40)

    def to_px(x, y):
        col = int((y_range[1] - y) / (y_range[1] - y_range[0]) * 800)
        row = int((x_range[1] - x) / (x_range[1] - x_range[0]) * 800)
        return col, row

    # draw points
    for pt in points[::5]:
        col, row = to_px(pt[0], pt[1])
        if 0 <= row < 800 and 0 <= col < 800:
            canvas[row, col] = (200, 200, 200)

    # draw barrel boxes
    for b in barrels_lidar:
        col, row = to_px(b["x"], b["y"])
        if 0 <= row < 800 and 0 <= col < 800:
            color = (0, 200, 0) if b["keep"] else (0, 0, 200)
            cv2.circle(canvas, (col, row), 6, color, 2)
            cv2.putText(canvas, f"{b['score']:.2f}", (col+4, row-4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)

    cv2.imwrite(str(out_path), canvas)
    print(f"BEV saved: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame_id", required=True)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    out_dir = Path(cfg["paths"]["output_dir"])

    with open(out_dir / "global_barrels.json") as f:
        data = json.load(f)
    global_barrels = data["barrels"] if "barrels" in data else data

    poses = load_poses(cfg["paths"]["poses_file"])
    fid = args.frame_id

    if fid not in poses:
        print(f"ERROR: frame {fid} not in poses file")
        sys.exit(1)

    T_lidar_to_global = poses[fid]
    T_global_to_lidar = np.linalg.inv(T_lidar_to_global)

    pcd_path = Path(cfg["paths"]["frames_dir"]) / f"{fid}.pcd"
    points = read_pcd(pcd_path)
    print(f"Loaded {len(points)} points from {pcd_path}")

    results = []
    for barrel in global_barrels:
        b_lidar = global_barrel_to_lidar_frame(barrel, T_global_to_lidar)
        s = score_barrel(points, b_lidar)
        results.append({**b_lidar, "score": s.composite, "n_pts": s.n_pts_in_box,
                        "occ": s.occlusion, "keep": s.keep, "reason": s.reason})

    kept = [r for r in results if r["keep"]]
    print(f"\n{'='*60}")
    print(f"Frame {fid}: {len(kept)}/{len(results)} barrels passed threshold")
    if results:
        print(f"Score: mean={np.mean([r['score'] for r in results]):.3f}  "
              f"max={np.max([r['score'] for r in results]):.3f}")
        print(f"Points in box: {[r['n_pts'] for r in results]}")

    # ── Z-error measurement (diagnostic only, never applied here) ─────────────
    # For barrels with at least 1 point in box, estimate the systematic Z error
    # by comparing projected barrel center Z to the median Z of matched points.
    z_errors = []
    for r in results:
        if r["n_pts"] < 3:
            continue
        mask = (
            (np.abs(points[:, 0] - r["x"]) < r["l"] / 2) &
            (np.abs(points[:, 1] - r["y"]) < r["w"] / 2) &
            (np.abs(points[:, 2] - r["z"]) < r["h"] / 2)
        )
        if mask.sum() >= 3:
            pts_z_median = float(np.median(points[mask, 2]))
            z_errors.append(r["z"] - pts_z_median)

    print(f"\n── Z-error diagnostic (T_global_to_lidar assumed correct) ──")
    if z_errors:
        mean_z_err = float(np.mean(z_errors))
        print(f"  Projected barrel Z vs matched point median Z:")
        print(f"  mean error = {mean_z_err:+.3f}m  (n={len(z_errors)} barrels)")
        if abs(mean_z_err) > 0.3:
            print(f"\n  [CALIBRATION HINT] Consistent Z bias detected: {mean_z_err:+.3f}m")
            print(f"  If this is reproducible across multiple frames, consider:")
            print(f"    config.yaml → calibration.z_offset: {-mean_z_err:.3f}")
            print(f"  Do NOT apply until confirmed across ≥3 frames.")
        else:
            print(f"  Z alignment looks good (bias < 0.3m). No correction needed.")
    else:
        print("  Not enough matched barrels to estimate Z error.")
    print(f"{'='*60}")

    if len(kept) == 0 and len(results) > 0:
        print("\n[WARNING] Zero barrels kept.")
        print("Possible causes: 1) pose coordinate frame mismatch, "
              "2) wrong ENU origin, 3) extreme Z bias")

    debug_dir = Path("debug/validation_frames")
    debug_dir.mkdir(parents=True, exist_ok=True)
    visualize_bev(points, results, fid, debug_dir / f"bev_{fid}.png")

    qa = {
        "frame_id": fid,
        "n_barrels_global": len(results),
        "n_barrels_kept": len(kept),
        "keep_rate": round(len(kept) / max(len(results), 1), 3),
        "mean_score": round(float(np.mean([r["score"] for r in results])), 3) if results else 0,
        "mean_n_pts": round(float(np.mean([r["n_pts"] for r in results])), 1) if results else 0,
        "z_error_mean": round(float(np.mean(z_errors)), 3) if z_errors else None,
        "z_correction_applied": False,
    }
    print(f"\nQA summary: {qa}")

    if qa["keep_rate"] < 0.1 and len(results) > 0:
        print("\n[FAIL] Keep rate < 10%. DO NOT proceed to full pipeline.")
        sys.exit(1)
    print("\n[PASS] Validation OK. Proceed to step 03.")


if __name__ == "__main__":
    main()
