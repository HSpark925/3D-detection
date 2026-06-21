#!/usr/bin/env python3
"""Build a review bundle from a YOLO-format dataset (e.g. mcity_2d).

Walks images/{train,val} + labels/{train,val}, writes browser-friendly review
JPEGs into the bundle's frames/ dir, converts YOLO cxcywh labels back to normalised xyxy,
and tags each frame with its split (train|val) and source prefix
(keep | mayped | mcity640) so the web app can show them in a small badge.

  python autolabel/build_mcity_review.py \
      --data /fs/scratch/PAS2119/year_5_data/mcity_2d \
      --out autolabel_runs/mcity_2d_review
"""
import argparse, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import yaml

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
SRC_PREFIXES = ("keep", "mayped", "mcity640")


def src_of(name: str) -> str:
    for s in SRC_PREFIXES:
        if name.startswith(s + "_"):
            return s
    return "?"


def write_review_image(task):
    src, dst, max_side, quality = task
    im = cv2.imread(src)
    if im is None:
        return False, src
    h, w = im.shape[:2]
    scale = 1.0
    if max_side and max_side > 0:
        scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        im = cv2.resize(im, (round(w * scale), round(h * scale)),
                        interpolation=cv2.INTER_AREA)
    ok = cv2.imwrite(dst, im, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return bool(ok), src


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="YOLO dataset root (must have images/ + labels/).")
    ap.add_argument("--out", required=True, help="Output review run dir.")
    ap.add_argument("--class-yaml", default="", help="Defaults to <data>/data.yaml.")
    ap.add_argument("--max-side", type=int, default=1280,
                    help="Downscale longest side of review images. Set <=0 to keep original size.")
    ap.add_argument("--quality", type=int, default=82, help="JPEG quality for review images.")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1),
                    help="Image conversion workers for downscaled JPEG review frames.")
    ap.add_argument("--symlink-images", action="store_true",
                    help="Symlink originals instead of writing downscaled JPEGs.")
    args = ap.parse_args()

    root = Path(args.data).resolve()
    yml = Path(args.class_yaml) if args.class_yaml else root / "data.yaml"
    raw = yaml.safe_load(yml.read_text())["names"]
    if isinstance(raw, dict):
        classes = {int(k): v for k, v in raw.items()}
    else:
        classes = {i: n for i, n in enumerate(raw)}

    out = Path(args.out).resolve()
    rev = out / "review"
    fdir = rev / "frames"
    fdir.mkdir(parents=True, exist_ok=True)

    items = []
    seen = set()
    for split in ("train", "val"):
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        if not img_dir.is_dir():
            continue
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in IMG_EXTS:
                continue
            name = img.name
            if name in seen:                          # disambiguate any collision
                name = f"{split}_{name}"
            seen.add(name)
            if args.symlink_images:
                review_img = name
                link = fdir / review_img
                if link.exists() or link.is_symlink():
                    link.unlink()
                link.symlink_to(img.resolve())
            else:
                review_img = f"{Path(name).stem}.jpg"
            boxes = []
            lbl = lbl_dir / f"{img.stem}.txt"
            if lbl.exists():
                for line in lbl.read_text().splitlines():
                    p = line.split()
                    if len(p) != 5:
                        continue
                    c = int(float(p[0]))
                    cx, cy, bw, bh = (float(p[1]), float(p[2]),
                                       float(p[3]), float(p[4]))
                    x1 = max(0.0, cx - bw / 2); y1 = max(0.0, cy - bh / 2)
                    x2 = min(1.0, cx + bw / 2); y2 = min(1.0, cy + bh / 2)
                    boxes.append([c, round(x1, 5), round(y1, 5),
                                  round(x2, 5), round(y2, 5), 1.0])
            items.append((img.resolve(), name, review_img, boxes, split, src_of(name)))

    if not args.symlink_images:
        tasks = [(str(img), str(fdir / review_img), args.max_side, args.quality)
                 for img, _name, review_img, _boxes, _split, _src in items]
        done = 0
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
            for ok, src in ex.map(write_review_image, tasks, chunksize=8):
                done += 1
                if not ok:
                    print(f"  failed image: {src}")
                if done % 100 == 0 or done == len(tasks):
                    print(f"  wrote {done}/{len(tasks)} review images", flush=True)

    manifest_frames = [{
        "name": name,
        "img": f"frames/{review_img}",
        "boxes": boxes,
        "split": split,
        "src": src,
    } for _img, name, review_img, boxes, split, src in items]

    manifest = {"run": out.name, "classes": classes, "frames": manifest_frames}
    (rev / "manifest.js").write_text(
        "window.MANIFEST = " + json.dumps(manifest) + ";\n")

    # reuse the standard review tool's index.html
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_review_tool import INDEX_HTML
    (rev / "index.html").write_text(INDEX_HTML)

    n_box = sum(len(f["boxes"]) for f in manifest_frames)
    n_by_split = {s: sum(1 for f in manifest_frames if f["split"] == s)
                  for s in ("train", "val")}
    print(f"review bundle: {rev}")
    print(f"  frames: {len(manifest_frames)}  (train={n_by_split['train']} val={n_by_split['val']})")
    print(f"  boxes:  {n_box}")
    print(f"\nlaunch:")
    print(f"  python autolabel/review_server.py --run {out} --gpus 0 --port 8000")


if __name__ == "__main__":
    main()
