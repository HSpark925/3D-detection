"""
Step 3 & 4: Project global barrels to each LiDAR frame, score, and filter.

Output: per_frame_labels/{frame_id}.json
  [{"barrel_id": 0, "x":..., "score": 0.72, "n_pts": 8, ...}, ...]
"""
import json
import struct
import numpy as np
from pathlib import Path
import yaml
import sys

sys.path.insert(0, str(Path(__file__).parent))
from utils.transform_utils import load_poses, global_barrel_to_lidar_frame
from utils.scoring_utils import composite_score


_PCD_DTYPE = np.dtype([
    ('x','f4'),('y','f4'),('z','f4'),('intensity','f4'),
    ('t','u4'),('reflectivity','u2'),('ring','u2'),('ambient','u2'),('range','u4'),
])

def read_pcd(path):
    with open(path, 'rb') as f:
        while True:
            line = f.readline().decode('utf-8', errors='ignore').strip()
            if line.startswith('DATA'):
                break
        data = f.read()
    pts = np.frombuffer(data, dtype=_PCD_DTYPE)
    valid = np.isfinite(pts['x']) & np.isfinite(pts['y'])
    pts = pts[valid]
    return np.stack([pts['x'], pts['y'], pts['z']], axis=1).astype(np.float32)


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    thr = cfg["thresholds"]
    out_dir = Path(cfg["paths"]["output_dir"]) / "per_frame_labels"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(Path(cfg["paths"]["output_dir"]) / "global_barrels.json") as f:
        global_barrels = json.load(f)

    poses = load_poses(cfg["paths"]["poses_file"])
    frames_dir = Path(cfg["paths"]["frames_dir"])
    pcd_files = sorted(frames_dir.glob("*.pcd"))

    print(f"Processing {len(pcd_files)} frames × {len(global_barrels)} barrels...")

    for pcd_path in pcd_files:
        fid = pcd_path.stem
        if fid not in poses:
            continue

        T_global = poses[fid]
        T_lidar = np.linalg.inv(T_global)

        points = read_pcd(pcd_path)

        # z_offset is 0.0 by default; only non-zero after explicit calibration
        z_offset = cfg.get("calibration", {}).get("z_offset", 0.0)

        frame_labels = []
        for barrel in global_barrels:
            b_lidar = global_barrel_to_lidar_frame(barrel, T_lidar, z_offset=z_offset)

            score, meta = composite_score(points, b_lidar, thr)
            if score < thr["min_composite_score"]:
                continue

            frame_labels.append({
                "barrel_id": barrel["id"],
                "x": b_lidar["x"], "y": b_lidar["y"], "z": b_lidar["z"],
                "l": b_lidar["l"], "w": b_lidar["w"], "h": b_lidar["h"],
                "yaw": b_lidar["yaw"],
                "score": score,
                **meta,
            })

        with open(out_dir / f"{fid}.json", "w") as f:
            json.dump(frame_labels, f)

    print(f"Done. Labels saved to {out_dir}")


if __name__ == "__main__":
    main()
