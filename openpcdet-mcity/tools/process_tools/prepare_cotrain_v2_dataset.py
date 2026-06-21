#!/usr/bin/env python3
"""
Co-training v2 dataset preparation:
  Source 1: CARLA sim barrel frames  (~6k)     → sim_ prefix, train only
  Source 2: CARLA sim empty frames   (~1k)     → empty_ prefix, train only
  Source 3: KITTI background         (1-2k)    → kitti_ prefix, train only (empty barrel labels)
  Source 4: Real traffic barrel      (77 train + 630 val)  → real_ prefix

  val = real val only (real-only evaluation, unchanged from v1)
"""
import argparse
import random
import shutil
from pathlib import Path

REAL_SRC  = Path("/fs/scratch/PAS2119/kitti_traffic_barrels/training")
SIM_SRC   = Path("/users/PAS2119/integin1212/carla_mcity/dataset_v4_clean_20k")
KITTI_SRC = Path("/fs/scratch/PAS2119/kitti/training")
OUT_ROOT  = Path("/users/PAS2119/integin1212/carla_mcity/dataset_cotrain_v2")


def convert_kitti_real_label(line: str):
    """KITTI TrafficBarrel (15 fields) → CustomDataset barrel label."""
    p = line.strip().split()
    if len(p) != 15 or p[0] != "TrafficBarrel":
        return None
    h, w, l = p[8], p[9], p[10]
    x, y, z = p[11], p[12], p[13]
    yaw     = p[14]
    return f"Barrel {h} {w} {l} {x} {y} {z} {yaw}"


def get_sim_barrel_frames(label_dir: Path):
    frames = []
    for f in sorted(label_dir.glob("*.txt")):
        content = f.read_text().strip()
        if content and all(l.split()[0] == "Barrel" for l in content.splitlines()):
            frames.append(f.stem)
    return frames


def get_sim_empty_frames(label_dir: Path):
    return [f.stem for f in sorted(label_dir.glob("*.txt"))
            if not f.read_text().strip()]


def get_kitti_bg_frames(label_dir: Path, velodyne_dir: Path):
    """KITTI frames that have Car/Pedestrian/Cyclist and matching .bin."""
    frames = []
    for f in sorted(label_dir.glob("*.txt")):
        classes = {l.split()[0] for l in f.read_text().splitlines() if l.strip()}
        if classes & {"Car", "Pedestrian", "Cyclist"}:
            if (velodyne_dir / f"{f.stem}.bin").exists():
                frames.append(f.stem)
    return frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim_ratio",      type=int,   default=40)
    parser.add_argument("--n_kitti",        type=int,   default=1500,
                        help="Number of KITTI background frames to sample")
    parser.add_argument("--n_empty",        type=int,   default=1000,
                        help="Number of CARLA empty frames to include")
    parser.add_argument("--seed",           type=int,   default=42)
    parser.add_argument("--out_root",       type=str,   default=str(OUT_ROOT))
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out_root)

    for d in ["velodyne", "labels", "ImageSets"]:
        (out / d).mkdir(parents=True, exist_ok=True)

    # ── Real data ──────────────────────────────────────────────────
    real_valid = []
    for f in sorted((REAL_SRC / "label_2").glob("*.txt")):
        fid   = f.stem
        lines = f.read_text().strip().splitlines()
        converted = [convert_kitti_real_label(l) for l in lines]
        converted = [l for l in converted if l]
        if converted and (REAL_SRC / "velodyne" / f"{fid}.bin").exists():
            real_valid.append(fid)
    print(f"[Real] valid frames: {len(real_valid)}")

    sim_barrel_ids = get_sim_barrel_frames(SIM_SRC / "labels")
    n_sim          = len(sim_barrel_ids)
    n_real_train   = max(1, n_sim // args.sim_ratio)
    n_real_train   = min(n_real_train, len(real_valid))

    rng.shuffle(real_valid)
    real_train_ids = sorted(real_valid[:n_real_train])
    real_val_ids   = sorted(real_valid[n_real_train:])
    print(f"  real train: {len(real_train_ids)}  real val: {len(real_val_ids)}")

    # ── CARLA sim barrel frames ────────────────────────────────────
    print(f"[Sim barrel] {n_sim} frames")

    # ── CARLA empty frames (cap at n_empty) ───────────────────────
    sim_empty_ids = get_sim_empty_frames(SIM_SRC / "labels")
    rng.shuffle(sim_empty_ids)
    sim_empty_ids = sorted(sim_empty_ids[:args.n_empty])
    print(f"[Sim empty]  using {len(sim_empty_ids)} / {len(get_sim_empty_frames(SIM_SRC / 'labels'))} frames")

    # ── KITTI background frames ────────────────────────────────────
    kitti_all = get_kitti_bg_frames(KITTI_SRC / "label_2", KITTI_SRC / "velodyne")
    rng.shuffle(kitti_all)
    kitti_ids = sorted(kitti_all[:args.n_kitti])
    print(f"[KITTI bg]   using {len(kitti_ids)} / {len(kitti_all)} frames")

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

    def copy_kitti(fid):
        new_id = f"kitti_{fid}"
        shutil.copy(KITTI_SRC / "velodyne" / f"{fid}.bin",
                    out / "velodyne" / f"{new_id}.bin")
        # Empty barrel label — KITTI background is used for FP regularization only
        (out / "labels" / f"{new_id}.txt").write_text("")
        return new_id

    print("\nCopying real frames...")
    real_train_new = [copy_real(fid) for fid in real_train_ids]
    real_val_new   = [copy_real(fid) for fid in real_val_ids]

    print("Copying sim barrel frames...")
    sim_barrel_new = [copy_sim_barrel(fid) for fid in sim_barrel_ids]

    print("Copying sim empty frames...")
    sim_empty_new  = [copy_sim_empty(fid) for fid in sim_empty_ids]

    print("Copying KITTI background frames...")
    kitti_new      = [copy_kitti(fid) for fid in kitti_ids]

    # ── ImageSets ─────────────────────────────────────────────────
    train_ids = sorted(real_train_new + sim_barrel_new + sim_empty_new + kitti_new)
    val_ids   = sorted(real_val_new)

    (out / "ImageSets" / "train.txt").write_text("\n".join(train_ids))
    (out / "ImageSets" / "val.txt").write_text("\n".join(val_ids))

    print(f"\n[Done] {out}")
    print(f"  train: {len(train_ids)}")
    print(f"    real={len(real_train_new)}  sim_barrel={len(sim_barrel_new)}  "
          f"sim_empty={len(sim_empty_new)}  kitti_bg={len(kitti_new)}")
    print(f"  val  : {len(val_ids)} (real only)")
    print(f"\n  sim:real ratio = {len(sim_barrel_new)}:{len(real_train_new)} "
          f"({len(sim_barrel_new)//max(1,len(real_train_new))}:1)")


if __name__ == "__main__":
    main()
