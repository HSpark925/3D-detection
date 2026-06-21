#!/usr/bin/env python3
"""
Co-training v3 dataset preparation:
  - sim:real ratio fixed at 40:1
  - real frames determined by available sim barrel count (n_real = n_sim_barrel / 40)
  - remaining real frames split into val + test
  - no KITTI background (excluded based on v2 experiment)

Sources:
  sim_barrel  : CARLA barrel-present frames  (sim_ prefix)
  sim_empty   : CARLA empty frames, capped   (empty_ prefix)
  real_train  : real traffic barrel frames   (real_ prefix, train split)
  real_val    : remaining real frames        (real_ prefix, val split)
  real_test   : held-out real frames         (real_ prefix, separate test.txt)

Usage:
  python prepare_cotrain_v3_dataset.py --sim_ratio 40 --n_empty 1000 \
      --val_ratio 0.8 --seed 42
  (val_ratio = fraction of non-train real frames → val; rest → test)
"""
import argparse
import random
import shutil
from pathlib import Path

REAL_SRC = Path("/fs/scratch/PAS2119/kitti_traffic_barrels/training")
SIM_SRC  = Path("/users/PAS2119/integin1212/carla_mcity/dataset_v4_clean_20k")
OUT_ROOT = Path("/users/PAS2119/integin1212/carla_mcity/dataset_cotrain_v3")


def convert_kitti_real_label(line: str):
    p = line.strip().split()
    if len(p) != 15 or p[0] != "TrafficBarrel":
        return None
    h, w, l = p[8], p[9], p[10]
    x, y, z = p[11], p[12], p[13]
    yaw      = p[14]
    return f"Barrel {h} {w} {l} {x} {y} {z} {yaw}"


def get_sim_barrel_frames(label_dir: Path):
    return [f.stem for f in sorted(label_dir.glob("*.txt"))
            if f.read_text().strip() and
            all(l.split()[0] == "Barrel" for l in f.read_text().splitlines())]


def get_sim_empty_frames(label_dir: Path):
    return [f.stem for f in sorted(label_dir.glob("*.txt"))
            if not f.read_text().strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim_ratio",  type=int,   default=40)
    parser.add_argument("--n_empty",    type=int,   default=1000)
    parser.add_argument("--val_ratio",  type=float, default=0.80,
                        help="Fraction of non-train real frames → val (rest → test)")
    parser.add_argument("--seed",       type=int,   default=42)
    parser.add_argument("--out_root",   type=str,   default=str(OUT_ROOT))
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out_root)

    for d in ["velodyne", "labels", "ImageSets"]:
        (out / d).mkdir(parents=True, exist_ok=True)

    # ── Real frames ────────────────────────────────────────────────
    real_valid = []
    for f in sorted((REAL_SRC / "label_2").glob("*.txt")):
        fid   = f.stem
        lines = f.read_text().strip().splitlines()
        converted = [convert_kitti_real_label(l) for l in lines]
        converted = [l for l in converted if l]
        if converted and (REAL_SRC / "velodyne" / f"{fid}.bin").exists():
            real_valid.append(fid)
    print(f"[Real] valid frames: {len(real_valid)}")

    # ── Sim barrel frames ──────────────────────────────────────────
    sim_barrel_ids = get_sim_barrel_frames(SIM_SRC / "labels")
    n_sim          = len(sim_barrel_ids)
    n_real_train   = max(1, n_sim // args.sim_ratio)
    n_real_train   = min(n_real_train, len(real_valid))
    print(f"[Sim barrel] {n_sim} frames → real train = {n_sim}/{args.sim_ratio} = {n_real_train}")

    rng.shuffle(real_valid)
    real_train_ids = sorted(real_valid[:n_real_train])
    real_remaining = real_valid[n_real_train:]

    # ── Val / Test split from remaining real ───────────────────────
    n_val = max(1, int(len(real_remaining) * args.val_ratio))
    real_val_ids  = sorted(real_remaining[:n_val])
    real_test_ids = sorted(real_remaining[n_val:])
    print(f"  real train={len(real_train_ids)}  val={len(real_val_ids)}  test={len(real_test_ids)}")

    # ── Sim empty frames ───────────────────────────────────────────
    sim_empty_ids = get_sim_empty_frames(SIM_SRC / "labels")
    rng.shuffle(sim_empty_ids)
    sim_empty_ids = sorted(sim_empty_ids[:args.n_empty])
    print(f"[Sim empty]  using {len(sim_empty_ids)} frames")

    # ── Copy files ─────────────────────────────────────────────────
    def copy_real(fid):
        new_id = f"real_{fid}"
        shutil.copy(REAL_SRC / "velodyne" / f"{fid}.bin",
                    out / "velodyne" / f"{new_id}.bin")
        lines   = (REAL_SRC / "label_2" / f"{fid}.txt").read_text().strip().splitlines()
        out_lbl = [convert_kitti_real_label(l) for l in lines if convert_kitti_real_label(l)]
        (out / "labels" / f"{new_id}.txt").write_text("\n".join(out_lbl))
        return new_id

    def copy_sim_barrel(fid):
        new_id = f"sim_{fid}"
        shutil.copy(SIM_SRC / "velodyne" / f"{fid}.bin",
                    out / "velodyne" / f"{new_id}.bin")
        shutil.copy(SIM_SRC / "labels"   / f"{fid}.txt",
                    out / "labels"   / f"{new_id}.txt")
        return new_id

    def copy_sim_empty(fid):
        new_id = f"empty_{fid}"
        shutil.copy(SIM_SRC / "velodyne" / f"{fid}.bin",
                    out / "velodyne" / f"{new_id}.bin")
        (out / "labels" / f"{new_id}.txt").write_text("")
        return new_id

    print("\nCopying real frames...")
    real_train_new = [copy_real(fid) for fid in real_train_ids]
    real_val_new   = [copy_real(fid) for fid in real_val_ids]
    real_test_new  = [copy_real(fid) for fid in real_test_ids]

    print("Copying sim barrel frames...")
    sim_barrel_new = [copy_sim_barrel(fid) for fid in sim_barrel_ids]

    print("Copying sim empty frames...")
    sim_empty_new  = [copy_sim_empty(fid) for fid in sim_empty_ids]

    # ── ImageSets ──────────────────────────────────────────────────
    train_ids = sorted(real_train_new + sim_barrel_new + sim_empty_new)
    val_ids   = sorted(real_val_new)
    test_ids  = sorted(real_test_new)

    (out / "ImageSets" / "train.txt").write_text("\n".join(train_ids))
    (out / "ImageSets" / "val.txt").write_text("\n".join(val_ids))
    (out / "ImageSets" / "test.txt").write_text("\n".join(test_ids))

    print(f"\n[Done] {out}")
    print(f"  train : {len(train_ids)}")
    print(f"    real={len(real_train_new)}  sim_barrel={len(sim_barrel_new)}  sim_empty={len(sim_empty_new)}")
    print(f"  val   : {len(val_ids)}  (real only)")
    print(f"  test  : {len(test_ids)}  (real only, held-out)")
    print(f"\n  sim:real ratio = {len(sim_barrel_new)}:{len(real_train_new)} "
          f"({len(sim_barrel_new)//max(1,len(real_train_new))}:1)")


if __name__ == "__main__":
    main()
