#!/usr/bin/env python3
"""Scan a review bundle's frames/ for byte-identical duplicates and write
<bundle>/review/duplicates.json that the UI consumes to dedupe navigation
and propagate decisions across all members of a duplicate cluster.

  python labeling_server/precompute_duplicates.py \\
      --bundle /fs/ess/PAS2099/louis/label_2d/autolabel_runs/mcity_2d_review

Cheap strategy: group by file size first (one stat call per frame), then md5
only within multi-file size buckets. Final result is the set of clusters
containing 2+ identical frames; the canonical member of each cluster (the
alphabetically first manifest name) is what stays visible in the UI.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True, help="Bundle dir (the parent of review/).")
    ap.add_argument("--block-size", type=int, default=1 << 20)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    review = Path(args.bundle) / "review"
    if not (review / "manifest.js").exists():
        sys.exit(f"manifest.js not found under {review}")

    mtxt = (review / "manifest.js").read_text()
    mani = json.loads(mtxt[mtxt.index("{"):mtxt.rindex("}") + 1])
    frames = mani["frames"]
    print(f"manifest: {len(frames)} frames")

    size_groups: dict[int, list[tuple[str, str]]] = defaultdict(list)
    t0 = time.time()
    for i, f in enumerate(frames):
        rp = os.path.realpath(review / f["img"])
        try:
            sz = os.path.getsize(rp)
        except OSError:
            continue
        size_groups[sz].append((f["name"], rp))
        if (i + 1) % 5000 == 0:
            print(f"  sized {i + 1}/{len(frames)} ({time.time() - t0:.1f}s)", flush=True)
    print(f"  sized all in {time.time() - t0:.1f}s")

    multi = [(sz, g) for sz, g in size_groups.items() if len(g) > 1]
    n_to_hash = sum(len(g) for _, g in multi)
    print(f"size-collisions to hash: {n_to_hash} files across {len(multi)} buckets")

    clusters: list[list[str]] = []
    n_hashed = 0
    t1 = time.time()
    for sz, group in multi:
        by_hash: dict[str, list[str]] = defaultdict(list)
        for name, path in group:
            with open(path, "rb") as fh:
                h = hashlib.md5(fh.read()).hexdigest()
            by_hash[h].append(name)
            n_hashed += 1
            if n_hashed % 500 == 0:
                print(f"  hashed {n_hashed}/{n_to_hash} ({time.time() - t1:.1f}s)",
                      flush=True)
        for h, names in by_hash.items():
            if len(names) > 1:
                clusters.append(sorted(names))

    # Sort clusters by canonical (first) name so UI navigation feels stable.
    clusters.sort(key=lambda c: c[0])
    out = review / "duplicates.json"
    out.write_text(json.dumps({"clusters": clusters}, separators=(",", ":")))

    total_dupes = sum(len(c) - 1 for c in clusters)
    print(f"\nwrote {out}")
    print(f"  duplicate clusters: {len(clusters)}")
    print(f"  redundant frames (will be hidden by default): {total_dupes}")
    print(f"  unique visible frames after dedup: {len(frames) - total_dupes}")


if __name__ == "__main__":
    main()
