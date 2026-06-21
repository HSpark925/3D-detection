#!/usr/bin/env python3
"""Cleanly merge several YOLO datasets into one directory.

Every source must have images/{train,val} and labels/{train,val}. Files are
symlinked into the output with a per-source prefix so names never collide;
train stays train, val stays val. A combined data.yaml is written.

Example:
  python autolabel/merge_datasets.py \
    --source keep:autolabel_runs/buckeyelot_yr4/verified \
    --source mcity640:data/640 \
    --source mayped:autolabel_runs/may_ped_person_car_top1/dataset \
    --class-yaml data/640/data.yaml \
    --out /fs/scratch/PAS2119/year_5_data/mcity_2d
"""
import argparse, json, shutil
from collections import Counter
from pathlib import Path
import cv2
import yaml
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(d: Path):
    return sorted(p for p in d.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS) if d.is_dir() else []


def link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)


def boxcount(lp: Path):
    return sum(1 for l in lp.read_text().splitlines() if l.strip()) if lp.exists() else 0


def _symlink(src: Path, dst: Path):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)


def place_image(src: Path, dst_noext: Path, max_side: int):
    """Place one image. max_side==0 -> symlink as-is. Otherwise symlink images
    already within max_side, and only re-encode (downscale) larger ones."""
    if max_side <= 0:
        dst = dst_noext.with_suffix(src.suffix)
        _symlink(src, dst)
        return dst
    try:
        with Image.open(src) as probe:
            w, h = probe.size
    except Exception:
        w = h = max_side + 1                     # force decode path on failure
    if max(w, h) <= max_side:                    # already small enough: symlink
        dst = dst_noext.with_suffix(src.suffix)
        _symlink(src, dst)
        return dst
    im = cv2.imread(str(src))                    # needs downscaling: re-encode
    if im is None:
        raise RuntimeError(f"unreadable image: {src}")
    h, w = im.shape[:2]
    s = max_side / max(h, w)
    im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    dst = dst_noext.with_suffix(".jpg")
    cv2.imwrite(str(dst), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", action="append", required=True,
                    help="tag:path of a YOLO dataset root (repeatable).")
    ap.add_argument("--class-yaml",
                    default="/fs/ess/PAS2099/louis/label_2d/configs/data_640.yaml")
    ap.add_argument("--out", required=True, help="Merged output directory.")
    ap.add_argument("--max-side", type=int, default=0,
                    help="If >0, re-encode every image to a JPEG with this longest "
                         "side (uniform resolution). 0 = symlink images as-is.")
    args = ap.parse_args()

    names = yaml.safe_load(Path(args.class_yaml).read_text())["names"]
    out = Path(args.out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    report = {}
    tot = {"images": Counter(), "boxes": Counter()}
    for spec in args.source:
        if ":" not in spec:
            raise SystemExit(f"--source must be tag:path, got: {spec}")
        tag, path = spec.split(":", 1)
        root = Path(path)
        c = {"images": Counter(), "boxes": Counter()}
        for split in ("train", "val"):
            for img in list_images(root / "images" / split):
                lbl = root / "labels" / split / f"{img.stem}.txt"
                name = f"{tag}_{img.stem}"
                place_image(img, out / "images" / split / name, args.max_side)
                outlbl = out / "labels" / split / f"{name}.txt"
                if lbl.exists():
                    if args.max_side > 0:
                        outlbl.write_text(lbl.read_text())   # normalised coords: copy
                    else:
                        link(lbl, outlbl)
                else:
                    outlbl.write_text("")
                c["images"][split] += 1
                c["boxes"][split] += boxcount(lbl)
                tot["images"][split] += 1
                tot["boxes"][split] += boxcount(lbl)
        report[tag] = {"root": str(root.resolve()),
                       "images": dict(c["images"]), "boxes": dict(c["boxes"])}

    data_yaml = {"path": str(out.resolve()), "train": "images/train",
                 "val": "images/val", "nc": len(names), "names": names}
    (out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))
    summary = {"out": str(out.resolve()),
               "total_images": dict(tot["images"]), "total_boxes": dict(tot["boxes"]),
               "sources": report}
    (out / "merge_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
