#!/usr/bin/env python3
"""Apply review-tool edits back onto an already-saved YOLO dataset.

Companion to apply_review.py, but for review bundles built from an existing
dataset with build_mcity_review.py (which have a review/manifest.js holding
normalised xyxy boxes) rather than from an auto-label run (raw/accepted.jsonl).

It reads the bundle's manifest.js + review_decisions.json, applies each frame's
edits (per-box delete / re-class / move) and manually-added boxes, then writes
YOLO cxcywh labels. Because the manifest already stores normalised boxes, no
image decode is needed.

Two modes:

  # non-destructive: write a fresh dataset, full-res images symlinked from --data
  python labeling_server/apply_review_bundle.py \
      --bundle autolabel_runs/mcity_2d_review \
      --data   /fs/scratch/PAS2119/year_5_data/mcity_2d \
      --out    /fs/scratch/PAS2119/year_5_data/mcity_2d_reviewed

  # in place: overwrite labels/ under the original dataset
  python labeling_server/apply_review_bundle.py \
      --bundle autolabel_runs/mcity_2d_review \
      --data   /fs/scratch/PAS2119/year_5_data/mcity_2d \
      --in-place

Frames are kept by default; mark a frame "discard" in the tool to drop it. Use
--keep-default discard to instead keep only frames explicitly marked "keep"
(matching the in-tool quick-train behaviour).
"""
import argparse, json, shutil, sys
from pathlib import Path
import yaml

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def load_manifest(path: Path) -> dict:
    """Parse the `window.MANIFEST = {...};` JS file into a dict."""
    txt = path.read_text()
    lo, hi = txt.find("{"), txt.rfind("}")
    if lo < 0 or hi < 0:
        sys.exit(f"could not find a JSON object in {path}")
    return json.loads(txt[lo:hi + 1])


def yolo_line(cls, x1, y1, x2, y2) -> str:
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    bw, bh = abs(x2 - x1), abs(y2 - y1)
    return (f"{int(cls)} {min(max(cx, 0), 1):.6f} {min(max(cy, 0), 1):.6f} "
            f"{min(bw, 1):.6f} {min(bh, 1):.6f}")


def frame_lines(frame: dict, edits: dict, adds: dict) -> list[str]:
    """Build the YOLO label lines for one frame after applying edits/adds."""
    name = frame["name"]
    fe = edits.get(name, {})
    lines = []
    for oi, b in enumerate(frame.get("boxes", [])):
        e = fe.get(str(oi), fe.get(oi, {})) or {}
        if e.get("del"):
            continue
        cls = e["cls"] if e.get("cls") is not None else b[0]
        box = e.get("box") or b[1:5]
        lines.append(yolo_line(cls, box[0], box[1], box[2], box[3]))
    for a in adds.get(name, []):
        if a.get("del"):
            continue
        lines.append(yolo_line(a["cls"], a["x1"], a["y1"], a["x2"], a["y2"]))
    return lines


def find_source_image(data: Path, split: str, name: str) -> Path | None:
    """Locate the original full-res image. build_mcity_review may have prefixed
    a colliding name with `<split>_`; try the raw name first, then stripped."""
    stem = name.rsplit(".", 1)[0]
    candidates = [stem]
    if stem.startswith(f"{split}_"):
        candidates.append(stem[len(split) + 1:])
    for cand in candidates:
        # exact name match first (keeps original extension)
        exact = data / "images" / split / name
        if exact.exists():
            return exact
        for ext in IMG_EXTS:
            p = data / "images" / split / f"{cand}{ext}"
            if p.exists():
                return p
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True,
                    help="Review bundle dir (parent of review/manifest.js).")
    ap.add_argument("--data", required=True,
                    help="Original YOLO dataset root the bundle was built from.")
    ap.add_argument("--decisions", default="",
                    help="review_decisions.json. Defaults to <bundle>/review_decisions.json.")
    ap.add_argument("--out", default="",
                    help="Write a new dataset here (non-destructive). Mutually exclusive with --in-place.")
    ap.add_argument("--in-place", action="store_true",
                    help="Overwrite labels/ under --data instead of writing a new dataset.")
    ap.add_argument("--keep-default", choices=("keep", "discard"), default="keep",
                    help="Status for frames with no explicit decision (default: keep).")
    ap.add_argument("--drop-discarded", action="store_true",
                    help="In --in-place mode, also delete the image+label of discarded frames "
                         "(default: leave their files untouched).")
    ap.add_argument("--copy", action="store_true",
                    help="In --out mode, copy images instead of symlinking.")
    args = ap.parse_args()

    if bool(args.out) == bool(args.in_place):
        sys.exit("choose exactly one of --out <dir> or --in-place")

    bundle = Path(args.bundle).resolve()
    data = Path(args.data).resolve()
    manifest = load_manifest(bundle / "review" / "manifest.js")
    frames = manifest["frames"]

    dec_path = Path(args.decisions) if args.decisions else bundle / "review_decisions.json"
    if not dec_path.exists():
        sys.exit(f"decisions file not found: {dec_path}\n"
                 f"(export it from the review tool, or pass --decisions)")
    dec_obj = json.loads(dec_path.read_text())
    decisions = dec_obj.get("decisions", {})
    edits = dec_obj.get("edits", {})
    adds = dec_obj.get("adds", {})

    def kept(name: str) -> bool:
        d = decisions.get(name)
        if d is None:
            return args.keep_default == "keep"
        return d == "keep"

    out = Path(args.out).resolve() if args.out else None
    if out:
        for s in ("train", "val"):
            (out / "images" / s).mkdir(parents=True, exist_ok=True)
            (out / "labels" / s).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0}
    box_counts = {"train": 0, "val": 0}
    dropped = 0
    missing_img = 0
    for f in frames:
        name = f["name"]
        split = f.get("split", "train")
        if not kept(name):
            dropped += 1
            if args.in_place and args.drop_discarded:
                src = find_source_image(data, split, name)
                if src:
                    src.unlink(missing_ok=True)
                lbl = data / "labels" / split / (src.stem + ".txt") if src else None
                if lbl:
                    lbl.unlink(missing_ok=True)
            continue

        lines = frame_lines(f, edits, adds)
        text = "\n".join(lines) + ("\n" if lines else "")

        if args.in_place:
            src = find_source_image(data, split, name)
            stem = (src.stem if src else name.rsplit(".", 1)[0])
            lbl_dir = data / "labels" / split
            lbl_dir.mkdir(parents=True, exist_ok=True)
            (lbl_dir / f"{stem}.txt").write_text(text)
        else:
            src = find_source_image(data, split, name)
            if src is None:
                missing_img += 1
                continue
            dst_img = out / "images" / split / src.name
            if dst_img.exists() or dst_img.is_symlink():
                dst_img.unlink()
            if args.copy:
                shutil.copy2(src, dst_img)
            else:
                dst_img.symlink_to(src.resolve())
            (out / "labels" / split / f"{src.stem}.txt").write_text(text)

        counts[split] += 1
        box_counts[split] += len(lines)

    if out:
        # carry the class map over from the source dataset's data.yaml
        src_yaml = data / "data.yaml"
        if src_yaml.exists():
            meta = yaml.safe_load(src_yaml.read_text())
            names = meta.get("names")
            nc = meta.get("nc", len(names) if names else None)
        else:
            names, nc = manifest.get("classes"), len(manifest.get("classes", {}))
        (out / "data.yaml").write_text(yaml.safe_dump(
            {"path": str(out.resolve()), "train": "images/train", "val": "images/val",
             "nc": nc, "names": names}, sort_keys=False))

    print(f"applied review edits ({'in place' if args.in_place else f'-> {out}'})")
    print(f"  kept:    train={counts['train']} val={counts['val']}  "
          f"({box_counts['train'] + box_counts['val']} boxes)")
    print(f"  dropped: {dropped}"
          + (f" (files deleted)" if args.in_place and args.drop_discarded else ""))
    if missing_img:
        print(f"  warning: {missing_img} kept frames had no source image under {data}/images (skipped)")


if __name__ == "__main__":
    main()
