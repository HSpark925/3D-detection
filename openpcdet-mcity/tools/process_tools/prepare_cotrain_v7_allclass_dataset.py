#!/usr/bin/env python3
"""
Co-training v7: all available data, object-instance-level class balancing.

Sources (ALL included, nothing discarded):
  CARLA barrel-only  (sim_*   prefix) — Barrel supervision
  CARLA car/ped      (simcp_* prefix) — Car / Pedestrian supervision
  Real barrel        (real_*  prefix) — real-domain Barrel
  KITTI train        (kitti_* prefix) — Car / Pedestrian

Balancing is NOT done by subsampling frames here.
Instead the DataLoader uses DistributedClassAwareWeightedSampler
with a per-frame weight derived from the target object distribution
(Barrel 50%, Car 25%, Pedestrian 25%).

Val splits:
  real_barrel_val   — held-out real Barrel frames (for Barrel AP monitoring)
  kitti_car_ped_val — KITTI val frames (for Car/Ped AP monitoring)

Usage:
  python prepare_cotrain_v7_allclass_dataset.py
  python prepare_cotrain_v7_allclass_dataset.py --dry_run
"""
import argparse
import pickle
import random
import shutil
from pathlib import Path
from typing import Optional

REAL_SRC          = Path("/fs/scratch/PAS2119/kitti_traffic_barrels/training")
SIM_SRC           = Path("/users/PAS2119/integin1212/carla_mcity/dataset_v4_clean_20k")
KITTI_SRC         = Path("/fs/scratch/PAS2119/kitti/training/velodyne")
KITTI_INFOS_TRAIN = Path("/fs/scratch/PAS2119/kitti/kitti_infos_train.pkl")
KITTI_INFOS_VAL   = Path("/fs/scratch/PAS2119/kitti/kitti_infos_val.pkl")
OUT_ROOT          = Path("/users/PAS2119/integin1212/carla_mcity/dataset_cotrain_v7_allclass")
OPENPCDET_DATA    = Path("/users/PAS2119/integin1212/OpenPCDet_mcity_clean/data")


# ── label helpers ─────────────────────────────────────────────────────────────

def _convert_real_barrel(line: str) -> Optional[str]:
    """KITTI-format TrafficBarrel → custom format (name h w l x y z yaw)."""
    p = line.strip().split()
    if len(p) != 15 or p[0] != "TrafficBarrel":
        return None
    h, w, l = p[8], p[9], p[10]
    x, y, z, yaw = p[11], p[12], p[13], p[14]
    return f"Barrel {h} {w} {l} {x} {y} {z} {yaw}"


def _kitti_box_to_line(name: str, box) -> Optional[str]:
    """gt_boxes_lidar row [x,y,z,l,w,h,yaw] → custom format."""
    if name not in ("Car", "Pedestrian"):
        return None
    x, y, z, l, w, h, yaw = box
    return f"{name} {h:.4f} {w:.4f} {l:.4f} {x:.4f} {y:.4f} {z:.4f} {yaw:.6f}"


# ── copy helpers ──────────────────────────────────────────────────────────────

def copy_real(fid: str, out: Path) -> str:
    new_id = f"real_{fid}"
    shutil.copy(REAL_SRC / "velodyne" / f"{fid}.bin",
                out / "velodyne" / f"{new_id}.bin")
    lines = (REAL_SRC / "label_2" / f"{fid}.txt").read_text().strip().splitlines()
    lbl = [_convert_real_barrel(l) for l in lines if _convert_real_barrel(l)]
    (out / "labels" / f"{new_id}.txt").write_text("\n".join(lbl))
    return new_id


def copy_sim_barrel(fid: str, out: Path) -> str:
    new_id = f"sim_{fid}"
    shutil.copy(SIM_SRC / "velodyne" / f"{fid}.bin",
                out / "velodyne" / f"{new_id}.bin")
    shutil.copy(SIM_SRC / "labels"   / f"{fid}.txt",
                out / "labels"   / f"{new_id}.txt")
    return new_id


def copy_sim_carped(fid: str, out: Path) -> str:
    """CARLA frames that contain Car / Pedestrian (no Barrel)."""
    new_id = f"simcp_{fid}"
    shutil.copy(SIM_SRC / "velodyne" / f"{fid}.bin",
                out / "velodyne" / f"{new_id}.bin")
    shutil.copy(SIM_SRC / "labels"   / f"{fid}.txt",
                out / "labels"   / f"{new_id}.txt")
    return new_id


def copy_kitti(info: dict, idx: int, out: Path, prefix: str = "kitti") -> str:
    new_id = f"{prefix}_{idx:06d}"
    lidar_idx = info["point_cloud"]["lidar_idx"]
    shutil.copy(KITTI_SRC / f"{lidar_idx}.bin",
                out / "velodyne" / f"{new_id}.bin")
    names = info["annos"]["name"]
    boxes = info["annos"]["gt_boxes_lidar"]
    lbl_lines = [
        _kitti_box_to_line(n, b.tolist())
        for n, b in zip(names, boxes)
        if _kitti_box_to_line(n, b.tolist()) is not None
    ]
    (out / "labels" / f"{new_id}.txt").write_text("\n".join(lbl_lines))
    return new_id


# ── frame collection ──────────────────────────────────────────────────────────

def get_sim_barrel_ids() -> list:
    lbl_dir = SIM_SRC / "labels"
    ids = []
    for f in sorted(lbl_dir.glob("*.txt")):
        classes = {l.split()[0] for l in f.read_text().splitlines() if l.strip()}
        if classes == {"Barrel"}:
            ids.append(f.stem)
    return ids


def get_sim_carped_ids() -> list:
    lbl_dir = SIM_SRC / "labels"
    ids = []
    for f in sorted(lbl_dir.glob("*.txt")):
        classes = {l.split()[0] for l in f.read_text().splitlines() if l.strip()}
        if classes and classes <= {"Car", "Pedestrian"}:
            ids.append(f.stem)
    return ids


def get_real_ids() -> list:
    ids = []
    for f in sorted((REAL_SRC / "label_2").glob("*.txt")):
        fid = f.stem
        lines = f.read_text().strip().splitlines()
        converted = [_convert_real_barrel(l) for l in lines if _convert_real_barrel(l)]
        if converted and (REAL_SRC / "velodyne" / f"{fid}.bin").exists():
            ids.append(fid)
    return ids


def load_kitti_infos(path: Path) -> list:
    with open(path, "rb") as f:
        infos = pickle.load(f)
    return [i for i in infos
            if any(n in ("Car", "Pedestrian") for n in i["annos"]["name"])]


# ── summary helpers ────────────────────────────────────────────────────────────

def _count_objects(ids: list, lbl_dir: Path, classes=("Barrel", "Car", "Pedestrian")) -> dict:
    from collections import Counter
    c = Counter()
    for fid in ids:
        f = lbl_dir / f"{fid}.txt"
        if f.exists():
            for l in f.read_text().splitlines():
                if l.strip():
                    name = l.split()[0]
                    if name in classes:
                        c[name] += 1
    return dict(c)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real_holdout",   type=float, default=0.10,
                        help="Fraction of real frames held out for val monitoring")
    parser.add_argument("--n_kitti_val",    type=int,   default=500,
                        help="KITTI val frames for Car/Ped AP evaluation")
    parser.add_argument("--seed",           type=int,   default=42)
    parser.add_argument("--dry_run",        action="store_true")
    args = parser.parse_args()

    rng = random.Random(args.seed)

    # ── collect all source frames ─────────────────────────────────────────────
    sim_barrel_ids = get_sim_barrel_ids()
    sim_carped_ids = get_sim_carped_ids()
    real_ids_all   = get_real_ids()
    kitti_train    = load_kitti_infos(KITTI_INFOS_TRAIN)
    kitti_val_all  = load_kitti_infos(KITTI_INFOS_VAL)

    # ── real: small holdout for Barrel AP monitoring ──────────────────────────
    rng.shuffle(real_ids_all)
    n_holdout    = max(30, int(len(real_ids_all) * args.real_holdout))
    real_train   = sorted(real_ids_all[n_holdout:])
    real_val     = sorted(real_ids_all[:n_holdout])

    # ── KITTI val sample ──────────────────────────────────────────────────────
    rng.shuffle(kitti_val_all)
    kitti_val_sample = kitti_val_all[:args.n_kitti_val]

    # ── counts ────────────────────────────────────────────────────────────────
    n_train = len(sim_barrel_ids) + len(sim_carped_ids) + len(real_train) + len(kitti_train)
    print(f"\n{'='*60}")
    print(f"  Co-training v7 allclass dataset")
    print(f"{'='*60}")
    print(f"  CARLA barrel  (sim_*)   : {len(sim_barrel_ids):5d} frames")
    print(f"  CARLA car/ped (simcp_*) : {len(sim_carped_ids):5d} frames")
    print(f"  Real barrel   (real_*)  : {len(real_train):5d} frames  (train)")
    print(f"  Real barrel   (real_*)  : {len(real_val):5d} frames  (val/monitoring)")
    print(f"  KITTI train   (kitti_*) : {len(kitti_train):5d} frames")
    print(f"  {'─'*40}")
    print(f"  Total train             : {n_train:5d} frames")
    print(f"\n  Val splits:")
    print(f"    real_barrel_val  : {len(real_val)} frames  (Barrel AP)")
    print(f"    kitti_car_ped_val: {len(kitti_val_sample)} frames  (Car/Ped AP)")

    # object-level summary
    from collections import Counter
    obj_counts: Counter = Counter()
    for fid in sim_barrel_ids:
        f = SIM_SRC / "labels" / f"{fid}.txt"
        for l in f.read_text().splitlines():
            if l.strip(): obj_counts[l.split()[0]] += 1
    for fid in sim_carped_ids:
        f = SIM_SRC / "labels" / f"{fid}.txt"
        for l in f.read_text().splitlines():
            if l.strip(): obj_counts[l.split()[0]] += 1
    for fid in real_train:
        for l in (REAL_SRC / "label_2" / f"{fid}.txt").read_text().splitlines():
            if _convert_real_barrel(l): obj_counts["Barrel"] += 1
    for info in kitti_train:
        for n in info["annos"]["name"]:
            if n in ("Car", "Pedestrian"): obj_counts[n] += 1

    total_obj = sum(obj_counts.values())
    print(f"\n  Object counts in train:")
    for cls in ("Barrel", "Car", "Pedestrian"):
        n = obj_counts.get(cls, 0)
        print(f"    {cls:<12}: {n:6d}  ({100*n/max(total_obj,1):.1f}%)")
    print(f"    {'─'*30}")
    print(f"    Total       : {total_obj:6d}")
    print(f"\n  → WeightedSampler target: Barrel 50%  Car 25%  Pedestrian 25%")
    print(f"{'='*60}\n")

    if args.dry_run:
        print("[dry_run] No files written.")
        return

    # ── create output dirs ────────────────────────────────────────────────────
    for d in ("velodyne", "labels", "ImageSets"):
        (OUT_ROOT / d).mkdir(parents=True, exist_ok=True)

    # ── copy files ────────────────────────────────────────────────────────────
    print("Copying CARLA barrel frames ...")
    sim_barrel_new = [copy_sim_barrel(fid, OUT_ROOT) for fid in sim_barrel_ids]

    print("Copying CARLA car/ped frames ...")
    sim_carped_new = [copy_sim_carped(fid, OUT_ROOT) for fid in sim_carped_ids]

    print("Copying real barrel train frames ...")
    real_train_new = [copy_real(fid, OUT_ROOT) for fid in real_train]

    print("Copying real barrel val frames ...")
    real_val_new = [copy_real(fid, OUT_ROOT) for fid in real_val]

    print(f"Copying KITTI train frames ({len(kitti_train)}) ...")
    kitti_train_new = [copy_kitti(info, i, OUT_ROOT, "kitti")
                       for i, info in enumerate(kitti_train)]

    print(f"Copying KITTI val frames ({len(kitti_val_sample)}) ...")
    kitti_val_new = [copy_kitti(info, i, OUT_ROOT, "kitti_val")
                     for i, info in enumerate(kitti_val_sample)]

    # ── ImageSets ─────────────────────────────────────────────────────────────
    train_ids = sorted(sim_barrel_new + sim_carped_new + real_train_new + kitti_train_new)
    (OUT_ROOT / "ImageSets" / "train.txt").write_text("\n".join(train_ids))
    (OUT_ROOT / "ImageSets" / "real_barrel_val.txt").write_text("\n".join(sorted(real_val_new)))
    (OUT_ROOT / "ImageSets" / "kitti_car_ped_val.txt").write_text("\n".join(sorted(kitti_val_new)))

    symlink = OPENPCDET_DATA / "cotrain_v7_allclass"
    print(f"\n[Done] {OUT_ROOT}")
    print(f"\nNext steps:")
    print(f"  1. ln -sfn {OUT_ROOT} {symlink}")
    print(f"  2. cd tools && python process_tools/create_custom_infos_from_cfg.py \\")
    print(f"         --cfg_file cfgs/custom_models/pointpillar_mcity_cotrain_v7_allclass.yaml")
    print(f"  3. torchrun --nproc_per_node=4 --master_port=18888 tools/train.py \\")
    print(f"         --launcher pytorch \\")
    print(f"         --cfg_file cfgs/custom_models/pointpillar_mcity_cotrain_v7_allclass.yaml \\")
    print(f"         --extra_tag cotrain_v7_allclass_50_25_25 --use_wandb")


if __name__ == "__main__":
    main()
