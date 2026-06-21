#!/usr/bin/env python3
"""Build an Experience-Replay (ER) fine-tune dataset.

Combines:
  * ALL of the new (human-verified) data         -> train + val
  * for each --replay-full root: ALL of its train -> train  (small prior sets)
  * for each --replay-sample root: a class-balanced sample of its train -> train
  * every prior val set                          -> val  (anti-forgetting guardrail)

All images/labels are symlinked, so the ER dataset costs almost no disk.

Example:
  python autolabel/build_er_finetune.py \
    --new-data autolabel_runs/buckeyelot_yr4/verified \
    --replay-full autolabel_runs/may_ped_person_car_top1/dataset \
    --replay-sample data/640 \
    --replay-count 1800 \
    --class-yaml data/640/data.yaml \
    --out autolabel_runs/buckeyelot_yr4/er_mix
"""
import argparse, json, random, shutil
from collections import Counter, defaultdict
from pathlib import Path
import yaml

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


def label_classes(lp: Path):
    s = set()
    if lp.exists():
        for line in lp.read_text().splitlines():
            p = line.split()
            if p:
                s.add(int(float(p[0])))
    return s


def image_for(images_dir: Path, stem: str):
    for ext in IMAGE_EXTS:
        c = images_dir / f"{stem}{ext}"
        if c.exists():
            return c
    return None


def boxcount(lp: Path):
    return sum(1 for l in lp.read_text().splitlines() if l.strip()) if lp.exists() else 0


def add_pair(root: Path, split: str, stem: str, out: Path, prefix: str,
             counts: dict) -> bool:
    """Symlink one image+label into the output dataset; return True on success."""
    img = image_for(root / "images" / split, stem)
    lbl = root / "labels" / split / f"{stem}.txt"
    if img is None:
        return False
    name = f"{prefix}_{stem}"
    link(img, out / "images" / split / f"{name}{img.suffix}")
    if lbl.exists():
        link(lbl, out / "labels" / split / f"{name}.txt")
    else:                                   # background image: empty label
        (out / "labels" / split / f"{name}.txt").write_text("")
    counts["images"][split] += 1
    counts["boxes"][split] += boxcount(lbl)
    return True


def sample_replay(root: Path, count: int, n_classes: int, seed: int):
    """Class-balanced sample of train label stems from one dataset root."""
    rng = random.Random(seed)
    all_labels = sorted((root / "labels" / "train").glob("*.txt"))
    by_class = defaultdict(list)
    for lp in all_labels:
        for c in label_classes(lp):
            by_class[c].append(lp.stem)
    for v in by_class.values():
        rng.shuffle(v)
    picked = {}
    quota = max(1, count // max(1, n_classes))
    for c in range(n_classes):
        for stem in by_class.get(c, [])[:quota]:
            picked[stem] = None
            if len(picked) >= count:
                return sorted(picked)
    rest = [lp.stem for lp in all_labels]
    rng.shuffle(rest)
    for stem in rest:
        picked[stem] = None
        if len(picked) >= count:
            break
    return sorted(picked)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new-data", required=True, help="Verified new dataset root (all of it is used).")
    ap.add_argument("--replay-full", action="append", default=[],
                    help="Prior dataset root included in FULL (repeatable).")
    ap.add_argument("--replay-sample", action="append", default=[],
                    help="Prior dataset root replay-SAMPLED from train (repeatable).")
    ap.add_argument("--replay-count", type=int, default=1800,
                    help="Total train images to sample across all --replay-sample roots.")
    ap.add_argument("--class-yaml",
                    default="/fs/ess/PAS2099/louis/label_2d/configs/data_640.yaml")
    ap.add_argument("--out", required=True, help="Output ER dataset dir.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    names = yaml.safe_load(Path(args.class_yaml).read_text())["names"]
    n_classes = len(names)
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {"images": Counter(), "boxes": Counter()}
    report = {}

    # 1. all new (verified) data
    new_root = Path(args.new_data)
    n_new = {"train": 0, "val": 0}
    for split in ("train", "val"):
        for img in list_images(new_root / "images" / split):
            if add_pair(new_root, split, img.stem, out, "new", counts):
                n_new[split] += 1
    report["new"] = n_new

    # 2. full prior datasets -> all train + all val
    for i, root in enumerate(args.replay_full):
        root = Path(root)
        tag = f"full{i}"
        c = {"train": 0, "val": 0}
        for split in ("train", "val"):
            for img in list_images(root / "images" / split):
                if add_pair(root, split, img.stem, out, tag, counts):
                    c[split] += 1
        report[f"replay_full[{root.name}]"] = c

    # 3. sampled prior datasets -> class-balanced train sample + all val
    per_root = max(1, args.replay_count // max(1, len(args.replay_sample))) \
        if args.replay_sample else 0
    for i, root in enumerate(args.replay_sample):
        root = Path(root)
        tag = f"smpl{i}"
        stems = sample_replay(root, per_root, n_classes, args.seed + i)
        c = {"train": 0, "val": 0}
        for stem in stems:
            if add_pair(root, "train", stem, out, tag, counts):
                c["train"] += 1
        for img in list_images(root / "images" / "val"):   # all val = guardrail
            if add_pair(root, "val", img.stem, out, tag, counts):
                c["val"] += 1
        report[f"replay_sample[{root.name}]"] = c

    data_yaml = {"path": str(out.resolve()), "train": "images/train",
                 "val": "images/val", "nc": n_classes, "names": names}
    (out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))
    summary = {"out": str(out.resolve()),
               "images": dict(counts["images"]), "boxes": dict(counts["boxes"]),
               "breakdown": report}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
