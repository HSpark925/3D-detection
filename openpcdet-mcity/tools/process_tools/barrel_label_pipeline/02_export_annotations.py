"""
Step 2: Export barrel annotations from Segments.ai → global_barrels.json

Output format:
    [{"id": 0, "x": ..., "y": ..., "z": ..., "l": 0.8, "w": 0.8, "h": 1.2, "yaw": 0.0}, ...]
"""
import json
from pathlib import Path
import numpy as np
import yaml
from segments import SegmentsClient


def quat_to_yaw(qx, qy, qz, qw):
    """Extract yaw from quaternion (rotation around Z)."""
    return np.arctan2(2*(qw*qz + qx*qy), 1 - 2*(qy*qy + qz*qz))


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    client = SegmentsClient(cfg["segments"]["api_key"])
    dataset = cfg["segments"]["dataset"]
    sample_name = cfg["segments"]["map_sample_name"]
    out_dir = Path(cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # find sample by name
    samples = client.get_samples(dataset)
    sample = next(s for s in samples if s.name == sample_name)

    label = client.get_label(sample.uuid, labelset="ground-truth")
    annotations = label.attributes.annotations

    barrels = []
    for i, ann in enumerate(annotations):
        if ann.type != "cuboid":
            continue
        p = ann.position
        d = ann.dimensions
        r = ann.rotation
        barrels.append({
            "id": i,
            "x": p.x, "y": p.y, "z": p.z,
            "l": cfg["barrel"]["l"],
            "w": cfg["barrel"]["w"],
            "h": cfg["barrel"]["h"],
            "yaw": quat_to_yaw(r.qx, r.qy, r.qz, r.qw),
            "category": ann.category_id,
        })

    out_path = out_dir / "global_barrels.json"
    with open(out_path, "w") as f:
        json.dump(barrels, f, indent=2)
    print(f"Exported {len(barrels)} barrels → {out_path}")


if __name__ == "__main__":
    main()
