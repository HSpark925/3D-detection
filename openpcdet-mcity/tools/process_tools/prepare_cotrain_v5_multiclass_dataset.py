#!/usr/bin/env python3
"""
Co-training v5 multiclass dataset preparation.

Ratios (75:15:10 default):
  CARLA barrel  (sim_*        prefix) — primary Barrel supervision
  Real barrel   (real_*       prefix) — real-domain Barrel adaptation
  KITTI Car/Ped (kitti_*      prefix) — Car / Pedestrian supervision
  No empty frames (KITTI background domain too different)

Two separate val splits:
  real_barrel_val  — Barrel AP on unseen real frames
  kitti_car_ped_val — Car/Ped AP on KITTI val frames (n_kitti_val sample)

Usage:
  python prepare_cotrain_v5_multiclass_dataset.py
  python prepare_cotrain_v5_multiclass_dataset.py --ratios 75:15:10 --n_kitti_val 500 --dry_run
"""
import argparse
import pickle
import random
import shutil
from pathlib import Path
from typing import Optional

REAL_SRC     = Path("/fs/scratch/PAS2119/kitti_traffic_barrels/training")
SIM_SRC      = Path("/users/PAS2119/integin1212/carla_mcity/dataset_v4_clean_20k")
KITTI_SRC    = Path("/fs/scratch/PAS2119/kitti/training/velodyne")
KITTI_INFOS_TRAIN = Path("/fs/scratch/PAS2119/kitti/kitti_infos_train.pkl")
KITTI_INFOS_VAL   = Path("/fs/scratch/PAS2119/kitti/kitti_infos_val.pkl")
OUT_ROOT_V5  = Path("/users/PAS2119/integin1212/carla_mcity/dataset_cotrain_v5_multiclass")
OUT_ROOT_V6  = Path("/users/PAS2119/integin1212/carla_mcity/dataset_cotrain_v6_allreal")
OUT_ROOT     = OUT_ROOT_V5
OPENPCDET_DATA_DIR = Path("/users/PAS2119/integin1212/OpenPCDet_mcity_clean/data")


def convert_real_label(line: str) -> Optional[str]:
    """KITTI-format real barrel label → CARLA format (name h w l x y z yaw)."""
    p = line.strip().split()
    if len(p) != 15 or p[0] != "TrafficBarrel":
        return None
    h, w, l = p[8], p[9], p[10]
    x, y, z, yaw = p[11], p[12], p[13], p[14]
    return f"Barrel {h} {w} {l} {x} {y} {z} {yaw}"


def get_sim_barrel_ids(label_dir: Path) -> list:
    return [
        f.stem for f in sorted(label_dir.glob("*.txt"))
        if f.read_text().strip()
        and all(ln.split()[0] == "Barrel" for ln in f.read_text().splitlines() if ln.strip())
    ]


def load_kitti_car_ped_infos(infos_path: Path) -> list:
    with open(infos_path, "rb") as f:
        infos = pickle.load(f)
    return [
        info for info in infos
        if any(n in ("Car", "Pedestrian") for n in info["annos"]["name"])
    ]


def box_to_carla_line(name: str, box) -> Optional[str]:
    """gt_boxes_lidar row [x,y,z,l,w,h,yaw] → CARLA label (name h w l x y z yaw)."""
    if name not in ("Car", "Pedestrian"):
        return None
    x, y, z, l, w, h, yaw = box
    return f"{name} {h:.4f} {w:.4f} {l:.4f} {x:.4f} {y:.4f} {z:.4f} {yaw:.6f}"


def copy_real(fid: str, out: Path) -> str:
    new_id = f"real_{fid}"
    shutil.copy(REAL_SRC / "velodyne" / f"{fid}.bin",
                out / "velodyne" / f"{new_id}.bin")
    lines = (REAL_SRC / "label_2" / f"{fid}.txt").read_text().strip().splitlines()
    lbl = [convert_real_label(l) for l in lines if convert_real_label(l)]
    (out / "labels" / f"{new_id}.txt").write_text("\n".join(lbl))
    return new_id


def copy_sim_barrel(fid: str, out: Path) -> str:
    new_id = f"sim_{fid}"
    shutil.copy(SIM_SRC / "velodyne" / f"{fid}.bin", out / "velodyne" / f"{new_id}.bin")
    shutil.copy(SIM_SRC / "labels"   / f"{fid}.txt", out / "labels"   / f"{new_id}.txt")
    return new_id


def copy_kitti(info: dict, idx: int, out: Path, prefix: str = "kitti") -> str:
    new_id = f"{prefix}_{idx:06d}"
    lidar_idx = info["point_cloud"]["lidar_idx"]
    shutil.copy(KITTI_SRC / f"{lidar_idx}.bin", out / "velodyne" / f"{new_id}.bin")
    names = info["annos"]["name"]
    boxes = info["annos"]["gt_boxes_lidar"]
    lbl_lines = [
        box_to_carla_line(n, b.tolist())
        for n, b in zip(names, boxes)
        if box_to_carla_line(n, b.tolist()) is not None
    ]
    (out / "labels" / f"{new_id}.txt").write_text("\n".join(lbl_lines))
    return new_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratios", default="75:15:10",
                        help="sim_barrel:real_barrel:kitti (proportions)")
    parser.add_argument("--use_all_real",   action="store_true",
                        help="Use all real frames for training (no held-out val/test)")
    parser.add_argument("--real_holdout",   type=float, default=0.15,
                        help="Fraction of real frames reserved for val+test")
    parser.add_argument("--real_val_ratio", type=float, default=0.80,
                        help="Of held-out real frames, fraction → val (rest → test)")
    parser.add_argument("--n_kitti_val",    type=int,   default=500,
                        help="KITTI val frames to copy for Car/Ped evaluation")
    parser.add_argument("--seed",           type=int,   default=42)
    parser.add_argument("--out_root",       default=None,
                        help="Output directory (default: v5 or v6 based on --use_all_real)")
    parser.add_argument("--dry_run",        action="store_true")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    if args.out_root is None:
        args.out_root = str(OUT_ROOT_V6 if args.use_all_real else OUT_ROOT_V5)
    out = Path(args.out_root)
    r_sim, r_real, r_kitti = [int(x) for x in args.ratios.split(":")]

    # ── Real barrel frames ────────────────────────────────────────────
    real_valid = []
    for f in sorted((REAL_SRC / "label_2").glob("*.txt")):
        fid = f.stem
        lines = f.read_text().strip().splitlines()
        converted = [convert_real_label(l) for l in lines if convert_real_label(l)]
        if converted and (REAL_SRC / "velodyne" / f"{fid}.bin").exists():
            real_valid.append(fid)
    rng.shuffle(real_valid)

    if args.use_all_real:
        real_train_ids = sorted(real_valid)
        real_val_ids   = []
        real_test_ids  = []
    else:
        n_holdout    = max(50, int(len(real_valid) * args.real_holdout))
        n_real_train = len(real_valid) - n_holdout
        n_real_val   = max(1, int(n_holdout * args.real_val_ratio))
        n_real_test  = n_holdout - n_real_val
        real_train_ids = sorted(real_valid[:n_real_train])
        real_val_ids   = sorted(real_valid[n_real_train : n_real_train + n_real_val])
        real_test_ids  = sorted(real_valid[n_real_train + n_real_val :])
    print(f"[Real barrel] total={len(real_valid)}  "
          f"train={len(real_train_ids)}  val={len(real_val_ids)}  test={len(real_test_ids)}"
          + ("  (all used for training)" if args.use_all_real else ""))

    # ── Derive sim / kitti train counts from ratios ───────────────────
    n_real_train = len(real_train_ids)
    n_sim_target   = int(n_real_train * r_sim   / r_real)
    n_kitti_target = int(n_real_train * r_kitti / r_real)

    # ── CARLA barrel frames ───────────────────────────────────────────
    all_sim_barrel = get_sim_barrel_ids(SIM_SRC / "labels")
    rng.shuffle(all_sim_barrel)
    sim_barrel_ids = sorted(all_sim_barrel[:n_sim_target])

    # ── KITTI Car/Ped train frames ────────────────────────────────────
    all_kitti_train = load_kitti_car_ped_infos(KITTI_INFOS_TRAIN)
    rng.shuffle(all_kitti_train)
    kitti_train_infos = all_kitti_train[:n_kitti_target]

    # ── KITTI Car/Ped val frames ──────────────────────────────────────
    all_kitti_val = load_kitti_car_ped_infos(KITTI_INFOS_VAL)
    rng.shuffle(all_kitti_val)
    kitti_val_infos = all_kitti_val[:args.n_kitti_val]

    # ── Summary ───────────────────────────────────────────────────────
    n_train = len(sim_barrel_ids) + len(real_train_ids) + len(kitti_train_infos)
    print(f"\n[Ratios {r_sim}:{r_real}:{r_kitti}]")
    print(f"  sim_barrel  : {len(sim_barrel_ids):5d}  ({100*len(sim_barrel_ids)/n_train:.1f}%)")
    print(f"  real_barrel : {len(real_train_ids):5d}  ({100*len(real_train_ids)/n_train:.1f}%)")
    print(f"  kitti_train : {len(kitti_train_infos):5d}  ({100*len(kitti_train_infos)/n_train:.1f}%)")
    print(f"  total train : {n_train}")
    print(f"\n[Val splits]")
    if args.use_all_real:
        print(f"  real_barrel_val  : NONE (all real used for training)")
    else:
        print(f"  real_barrel_val  : {len(real_val_ids)} frames  (Barrel AP)")
        print(f"  real_barrel_test : {len(real_test_ids)} frames  (held-out)")
    print(f"  kitti_car_ped_val: {len(kitti_val_infos)} frames  (Car/Ped AP)")

    if args.dry_run:
        print("\n[dry_run] No files written.")
        return

    # ── Create output dirs ────────────────────────────────────────────
    for d in ("velodyne", "labels", "ImageSets"):
        (out / d).mkdir(parents=True, exist_ok=True)

    # ── Copy files ────────────────────────────────────────────────────
    print("\nCopying real barrel frames...")
    real_train_new = [copy_real(fid, out) for fid in real_train_ids]
    real_val_new   = [copy_real(fid, out) for fid in real_val_ids]
    real_test_new  = [copy_real(fid, out) for fid in real_test_ids]

    print("Copying CARLA barrel frames...")
    sim_barrel_new = [copy_sim_barrel(fid, out) for fid in sim_barrel_ids]

    print("Copying KITTI Car/Ped train frames...")
    kitti_train_new = [copy_kitti(info, i, out, "kitti") for i, info in enumerate(kitti_train_infos)]

    print(f"Copying KITTI Car/Ped val frames ({len(kitti_val_infos)})...")
    kitti_val_new = [copy_kitti(info, i, out, "kitti_val") for i, info in enumerate(kitti_val_infos)]

    # ── ImageSets ─────────────────────────────────────────────────────
    train_ids = sorted(sim_barrel_new + real_train_new + kitti_train_new)
    (out / "ImageSets" / "train.txt").write_text("\n".join(train_ids))
    (out / "ImageSets" / "kitti_car_ped_val.txt").write_text("\n".join(sorted(kitti_val_new)))
    if not args.use_all_real:
        (out / "ImageSets" / "real_barrel_val.txt").write_text("\n".join(sorted(real_val_new)))
        (out / "ImageSets" / "real_barrel_test.txt").write_text("\n".join(sorted(real_test_new)))

    symlink = OPENPCDET_DATA_DIR / "cotrain_v5_multiclass"
    print(f"\n[Done] {out}")
    print(f"\nNext steps:")
    print(f"  1. ln -s {out} {symlink}")
    print(f"  2. cd tools && python process_tools/create_custom_infos_from_cfg.py \\")
    print(f"         --cfg_file ../cfgs/custom_models/pointpillar_mcity_cotrain_v5_multiclass.yaml")
    print(f"     # generates: custom_infos_train.pkl + custom_infos_real_barrel_val.pkl + dbinfos")
    print(f"  3. python process_tools/create_custom_infos_from_cfg.py \\")
    print(f"         --cfg_file ../cfgs/dataset_configs/mcity_cotrain_v5_kitti_val.yaml")
    print(f"     # generates: custom_infos_kitti_car_ped_val.pkl (no db rebuild)")
    print(f"  4. Train from OpenPCDet root:")
    print(f"     torchrun --nproc_per_node=4 --master_port=18888 tools/train.py \\")
    print(f"         --launcher pytorch \\")
    print(f"         --cfg_file cfgs/custom_models/pointpillar_mcity_cotrain_v5_multiclass.yaml \\")
    print(f"         --extra_tag cotrain_v5_75_15_10 --use_wandb --wandb_project mcity-barrels")


if __name__ == "__main__":
    main()
