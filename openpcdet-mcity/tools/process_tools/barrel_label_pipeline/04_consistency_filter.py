"""
Step 4b: Temporal consistency filter.
A barrel detection is kept only if it also appears in >=min_consistency
fraction of neighboring frames.
"""
import json
from pathlib import Path
import yaml


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    thr = cfg["thresholds"]
    label_dir = Path(cfg["paths"]["output_dir"]) / "per_frame_labels"
    out_dir   = Path(cfg["paths"]["output_dir"]) / "per_frame_labels_filtered"
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_ids = sorted([p.stem for p in label_dir.glob("*.json")])
    W = thr["consistency_window"]
    min_c = thr["min_consistency"]

    # build barrel_id → set of frames where it appears
    barrel_frames: dict[int, set] = {}
    all_labels: dict[str, list] = {}
    for fid in frame_ids:
        with open(label_dir / f"{fid}.json") as f:
            labels = json.load(f)
        all_labels[fid] = labels
        for lb in labels:
            barrel_frames.setdefault(lb["barrel_id"], set()).add(fid)

    kept_total = 0
    for i, fid in enumerate(frame_ids):
        neighbors = frame_ids[max(0, i-W): i+W+1]
        filtered = []
        for lb in all_labels[fid]:
            bid = lb["barrel_id"]
            present_in = sum(1 for n in neighbors if n in barrel_frames.get(bid, set()))
            consistency = present_in / len(neighbors)
            if consistency >= min_c:
                lb["consistency"] = consistency
                filtered.append(lb)
        kept_total += len(filtered)
        with open(out_dir / f"{fid}.json", "w") as f:
            json.dump(filtered, f)

    print(f"Consistency filter done. Kept {kept_total} labels across {len(frame_ids)} frames.")
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
