#!/usr/bin/env python3
"""Re-point a review bundle's frames/ symlinks at higher-resolution source images.

The bundle's manifest stores normalised xyxy boxes, so swapping the on-disk
images for higher-resolution versions doesn't require any label change. The
running review_server has no in-memory image cache (cv2.imread re-reads on each
SAM request), so this is safe to run live; the browser side just needs a
hard-reload to drop cached JPEGs.

  python labeling_server/upgrade_bundle_resolution.py \\
      --bundle /fs/ess/PAS2099/louis/label_2d/autolabel_runs/mcity_2d_review
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


# (prefix, root). For each filename that starts with `<prefix>_`, drop the
# prefix + extension, then look up `<root>/images/{train,val}/<rest>.<ext>`.
DEFAULT_MAP = [
    ("keep_",     "/fs/ess/PAS2099/louis/det-2d/autolabel_runs/buckeyelot_yr4/verified"),
    ("mayped_",   "/fs/ess/PAS2099/louis/det-2d/autolabel_runs/may_ped_person_car_top1/dataset"),
    ("mcity640_", "/fs/scratch/PAS2119/year_5_data/final_2d"),
]
EXTS = (".png", ".jpg", ".jpeg")


def find_source(root: Path, base: str) -> Path | None:
    for split in ("train", "val"):
        for ext in EXTS:
            cand = root / "images" / split / f"{base}{ext}"
            if cand.exists():
                return cand
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True,
                    help="Bundle dir (the parent of review/).")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print what would change without modifying anything.")
    args = ap.parse_args()

    frames = Path(args.bundle) / "review" / "frames"
    if not frames.is_dir():
        sys.exit(f"not a bundle: {frames} does not exist")

    counts = {p: {"upgraded": 0, "missing": 0} for p, _ in DEFAULT_MAP}
    unmapped = 0
    already = 0

    for f in sorted(frames.iterdir()):
        name = f.name
        match = next(((p, r) for p, r in DEFAULT_MAP if name.startswith(p)), None)
        if match is None:
            unmapped += 1
            continue
        prefix, root = match
        base = name[len(prefix):].rsplit(".", 1)[0]
        src = find_source(Path(root), base)
        if src is None:
            counts[prefix]["missing"] += 1
            continue
        target = src.resolve()
        if f.is_symlink() and f.resolve() == target:
            already += 1
            continue
        if args.dry_run:
            print(f"  would link {name} -> {target}")
        else:
            tmp = f.with_suffix(f.suffix + ".__new__")
            if tmp.exists() or tmp.is_symlink():
                tmp.unlink()
            tmp.symlink_to(target)
            tmp.replace(f)
        counts[prefix]["upgraded"] += 1

    print()
    for prefix, root in DEFAULT_MAP:
        c = counts[prefix]
        print(f"  {prefix:11s} upgraded={c['upgraded']:6d}  missing_source={c['missing']:5d}  ({root})")
    print(f"  already-upgraded: {already}")
    print(f"  unmapped (no known prefix): {unmapped}")


if __name__ == "__main__":
    main()
