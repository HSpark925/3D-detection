"""
Step 5: Export final labels in OpenPCDet custom format.

Output per frame (labels/{frame_id}.txt):
    Barrel h w l x y z yaw
    Barrel h w l x y z yaw
    ...
"""
import json
from pathlib import Path
import yaml


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    label_dir = Path(cfg["paths"]["output_dir"]) / "per_frame_labels_filtered"
    out_dir   = Path(cfg["paths"]["output_dir"]) / "openpcdet_labels"
    out_dir.mkdir(parents=True, exist_ok=True)

    json_files = sorted(label_dir.glob("*.json"))
    total_boxes = 0

    for jf in json_files:
        with open(jf) as f:
            labels = json.load(f)

        lines = []
        for lb in labels:
            h, w, l = lb["h"], lb["w"], lb["l"]
            x, y, z = lb["x"], lb["y"], lb["z"]
            yaw = lb["yaw"]
            # OpenPCDet custom format: class h w l x y z yaw
            lines.append(f"Barrel {h:.4f} {w:.4f} {l:.4f} {x:.4f} {y:.4f} {z:.4f} {yaw:.6f}")

        (out_dir / f"{jf.stem}.txt").write_text("\n".join(lines))
        total_boxes += len(lines)

    print(f"Exported {total_boxes} barrel labels across {len(json_files)} frames → {out_dir}")


if __name__ == "__main__":
    main()
