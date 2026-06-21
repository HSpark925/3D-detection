#!/usr/bin/env python3
"""
Distance-bin based rebalancing for CARLA barrel dataset.

Two modes:
  Phase 1 (use now, before mid-range collection):
    --max_near N   Cap 0-10m barrel frames to N, keep everything else.
                   Use this to thin out the near-range before collecting
                   new 10-30m single-barrel frames.

  Phase 2 (use after mid-range collection):
    --target       Bin-ratio rebalancing toward 0-10m:30% / 10-20m:40% / 20-30m:30%.
                   Run this once mid-range frames are available.

Non-barrel frames (empty, car, pedestrian) are always kept.

Examples:
    # Phase 1 dry-run: cap 0-10m to 2000 frames
    python rebalance_dataset.py --data_root /path/to/data --max_near 2000 --dry_run

    # Phase 1 execute
    python rebalance_dataset.py --data_root /path/to/data --max_near 2000

    # Phase 2 (after new collection)
    python rebalance_dataset.py --data_root /path/to/data --target --dry_run
    python rebalance_dataset.py --data_root /path/to/data --target
"""
import argparse
import math
import random
from pathlib import Path

TARGET_RATIOS = {"0-10m": 0.30, "10-20m": 0.40, "20-30m": 0.30}
BINS = [("0-10m", 0.0, 10.0), ("10-20m", 10.0, 20.0), ("20-30m", 20.0, 30.0)]


def closest_barrel_dist(label_path: Path):
    content = label_path.read_text().strip()
    if not content:
        return None
    dists = [math.hypot(float(p[4]), float(p[5]))
             for line in content.splitlines()
             for p in [line.split()]
             if len(p) >= 8 and p[0] == "Barrel"]
    return min(dists) if dists else None


def assign_bin(d: float):
    for name, lo, hi in BINS:
        if lo <= d < hi:
            return name
    return None


def classify(lbl_dir: Path):
    bin_frames  = {b[0]: [] for b in BINS}
    other_frames = []
    for f in sorted(lbl_dir.glob("*.txt")):
        d = closest_barrel_dist(f)
        if d is None:
            other_frames.append(f.stem)
            continue
        b = assign_bin(d)
        if b:
            bin_frames[b].append(f.stem)
        else:
            other_frames.append(f.stem)
    return bin_frames, other_frames


def print_dist(bin_frames):
    total = sum(len(v) for v in bin_frames.values())
    for name, _, _ in BINS:
        cnt = len(bin_frames[name])
        bar = "█" * int(cnt / max(total, 1) * 30)
        print(f"  {name:8s}: {cnt:6,}  ({100*cnt/max(total,1):.1f}%)  {bar}")
    print(f"  합계    : {total:,}")


def execute_drop(drop_ids, lbl_dir, vel_dir, imagesets_dir, dry_run):
    if not drop_ids:
        print("삭제할 프레임 없음.")
        return

    if dry_run:
        print(f"\n[DRY RUN] 삭제 예정: {len(drop_ids):,}개")
        return

    for fid in drop_ids:
        for p in [lbl_dir / f"{fid}.txt", vel_dir / f"{fid}.bin"]:
            try:
                p.unlink()
            except FileNotFoundError:
                pass
    print(f"\n{len(drop_ids):,}개 삭제 완료.")

    for split_file in ["train.txt", "val.txt"]:
        sf = imagesets_dir / split_file
        if not sf.exists():
            continue
        ids = [l for l in sf.read_text().splitlines()
               if l.strip() and l.strip() not in drop_ids]
        sf.write_text("\n".join(ids) + "\n")
        print(f"  {split_file}: {len(ids):,} 프레임")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--max_near",  type=int,  default=None,
                        help="Phase 1: cap 0-10m barrel frames to this number")
    parser.add_argument("--target",    action="store_true",
                        help="Phase 2: bin-ratio rebalancing (30/40/30)")
    parser.add_argument("--seed",      type=int,  default=42)
    parser.add_argument("--dry_run",   action="store_true")
    args = parser.parse_args()

    if not args.max_near and not args.target:
        parser.error("--max_near N 또는 --target 중 하나를 지정하세요.")

    rng  = random.Random(args.seed)
    root = Path(args.data_root)
    lbl_dir        = root / "labels"
    vel_dir        = root / "velodyne"
    imagesets_dir  = root / "ImageSets"

    bin_frames, other_frames = classify(lbl_dir)

    print("── 현재 분포 ─────────────────────────────────")
    print_dist(bin_frames)
    print(f"  기타(empty/car/ped/>30m): {len(other_frames):,}")

    drop_ids = set()

    # ── Phase 1: cap 0-10m ────────────────────────────────────────
    if args.max_near is not None:
        near = bin_frames["0-10m"][:]
        rng.shuffle(near)
        keep_n = min(args.max_near, len(near))
        drop_ids.update(near[keep_n:])
        print(f"\n[Phase 1] 0-10m 유지: {keep_n:,} / {len(near):,} "
              f"(삭제 {len(near)-keep_n:,})")

    # ── Phase 2: target ratio rebalancing ─────────────────────────
    if args.target:
        # target_total = determined by smallest non-empty bin relative to its ratio
        valid_bins = [(n, len(bin_frames[n])) for n, _, _ in BINS
                      if len(bin_frames[n]) > 0]
        if not valid_bins:
            print("배럴 프레임 없음.")
            return

        target_total = min(cnt / TARGET_RATIOS[name] for name, cnt in valid_bins)
        target_total = int(target_total)

        print(f"\n[Phase 2] 목표 총 배럴: {target_total:,}")
        for name, _, _ in BINS:
            target_cnt = int(target_total * TARGET_RATIOS[name])
            actual = bin_frames[name][:]
            keep   = min(target_cnt, len(actual))
            rng.shuffle(actual)
            drop_ids.update(actual[keep:])
            print(f"  {name:8s}: keep {keep:5,} / {len(actual):5,}  "
                  f"(target {target_cnt:,}  {TARGET_RATIOS[name]:.0%})")

    # ── 최종 통계 예측 ────────────────────────────────────────────
    total_drop = len(drop_ids)
    remaining_barrel = sum(
        len([f for f in v if f not in drop_ids])
        for v in bin_frames.values()
    )
    print(f"\n삭제 예정: {total_drop:,}  유지 배럴: {remaining_barrel:,}  "
          f"유지 기타: {len(other_frames):,}")

    execute_drop(drop_ids, lbl_dir, vel_dir, imagesets_dir, args.dry_run)

    if not args.dry_run:
        print("\n이후 단계:")
        print("  conda activate carla0912 && bash tools/scripts/collect_v4_clean.sh")
        print("  → 10-30m 단일 배럴 시나리오로 추가 수집 후 --target 으로 재밸런싱")


if __name__ == "__main__":
    main()
