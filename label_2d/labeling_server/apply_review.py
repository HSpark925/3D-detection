#!/usr/bin/env python3
"""Turn human review decisions into a verified YOLO dataset.

Reads review_decisions.json (exported from the review tool) plus the
auto-label run's accepted.jsonl, keeps only frames marked "keep", and
writes a full-resolution 18-class YOLO dataset split into train/val.

  python autolabel/apply_review.py \
      --run autolabel_runs/buckeyelot_yr4 \
      --decisions review_decisions.json \
      --out autolabel_runs/buckeyelot_yr4/verified \
      --val-fraction 0.1
"""
import argparse, json, random, shutil, sys
from pathlib import Path
import cv2
import yaml


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="Auto-label run dir (has raw/accepted.jsonl, summary.json).")
    ap.add_argument("--decisions", required=True, help="review_decisions.json exported from the tool.")
    ap.add_argument("--out", required=True, help="Output verified dataset dir.")
    ap.add_argument("--class-yaml",
                    default="/fs/ess/PAS2099/louis/label_2d/configs/data_640.yaml")
    ap.add_argument("--frames", default="", help="Original frame dir. Defaults to summary.json frames_dir.")
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--copy", action="store_true", help="Copy images instead of symlinking.")
    args = ap.parse_args()

    run = Path(args.run)
    accepted = {json.loads(l)["image"]: json.loads(l)
                for l in (run / "raw" / "accepted.jsonl").read_text().splitlines() if l.strip()}
    frames_dir = Path(args.frames) if args.frames else \
        Path(json.loads((run / "summary.json").read_text())["frames_dir"])

    dec_obj = json.loads(Path(args.decisions).read_text())
    decisions = dec_obj.get("decisions", dec_obj)
    edits = dec_obj.get("edits", {})
    adds = dec_obj.get("adds", {})
    kept = sorted(n for n, v in decisions.items() if v == "keep")
    if not kept:
        sys.exit("No frames marked 'keep' in decisions file.")
    missing = [n for n in kept if n not in accepted]
    if missing:
        print(f"warning: {len(missing)} kept frames not in accepted.jsonl (skipped)")
        kept = [n for n in kept if n in accepted]

    class_yaml = yaml.safe_load(Path(args.class_yaml).read_text())
    names = class_yaml["names"]

    rng = random.Random(args.seed)
    rng.shuffle(kept)
    n_val = round(len(kept) * args.val_fraction)
    split = {n: ("val" if i < n_val else "train") for i, n in enumerate(kept)}

    out = Path(args.out)
    for s in ("train", "val"):
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0}
    boxes = {"train": 0, "val": 0}
    for name in kept:
        s = split[name]
        src = frames_dir / name
        im = cv2.imread(str(src))
        if im is None:
            print(f"  skip unreadable {name}")
            continue
        h, w = im.shape[:2]
        dst_img = out / "images" / s / name
        if dst_img.exists() or dst_img.is_symlink():
            dst_img.unlink()
        if args.copy:
            shutil.copy2(src, dst_img)
        else:
            dst_img.symlink_to(src.resolve())
        frame_edits = edits.get(name, {})
        lines = []
        for i, d in enumerate(accepted[name].get("detections", [])):
            edit = frame_edits.get(str(i), frame_edits.get(i, {}))
            if edit.get("del"):
                continue
            cls = edit["cls"] if edit.get("cls") is not None else d["class_id"]
            ebox = edit.get("box")
            if ebox:                       # moved / resized (normalised xyxy)
                x1n, y1n, x2n, y2n = ebox
                cx, cy = (x1n + x2n) / 2, (y1n + y2n) / 2
                bw, bh = abs(x2n - x1n), abs(y2n - y1n)
            else:
                x1, y1, x2, y2 = d["box_xyxy"]
                cx = ((x1 + x2) / 2) / w
                cy = ((y1 + y2) / 2) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
            cx, cy = min(max(cx, 0), 1), min(max(cy, 0), 1)
            bw, bh = min(bw, 1), min(bh, 1)
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        # manually drawn boxes (normalised xyxy, already 0..1)
        for a in adds.get(name, []):
            if a.get("del"):
                continue
            x1, y1, x2, y2 = a["x1"], a["y1"], a["x2"], a["y2"]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            bw, bh = abs(x2 - x1), abs(y2 - y1)
            lines.append(f"{a['cls']} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (out / "labels" / s / (name.rsplit('.', 1)[0] + ".txt")).write_text(
            "\n".join(lines) + ("\n" if lines else ""))
        counts[s] += 1
        boxes[s] += len(lines)

    (out / "data.yaml").write_text(yaml.safe_dump(
        {"path": str(out.resolve()), "train": "images/train", "val": "images/val",
         "nc": class_yaml.get("nc", len(names)), "names": names}, sort_keys=False))

    print(f"\nverified dataset: {out}")
    print(f"  train: {counts['train']} imgs / {boxes['train']} boxes")
    print(f"  val:   {counts['val']} imgs / {boxes['val']} boxes")
    print(f"  images {'copied' if args.copy else 'symlinked'} at full resolution.")
    print("  (run your 640 preprocess on this dir, or merge into the configs/data_640.yaml dataset, before training.)")


if __name__ == "__main__":
    main()
