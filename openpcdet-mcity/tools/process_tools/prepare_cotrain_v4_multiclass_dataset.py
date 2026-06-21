#!/usr/bin/env python3
"""
Co-training v4 multiclass dataset preparation.

Mixes three sources for a sim-dominant multiclass setup:
  CARLA barrel  (sim_*   prefix) — primary barrel supervision
  Real barrel   (real_*  prefix) — real-domain barrel adaptation
  KITTI Car/Ped (kitti_* prefix) — auxiliary Car/Ped regularization
  CARLA empty   (empty_* prefix) — optional FP suppression

Sampling ratios (--ratios sim:real:kitti, default 75:17:8):
  Fix real_train count (all real minus held-out val/test), then derive
  sim and kitti counts to match target ratios. Counts are capped by
  available data.

Usage:
  python prepare_cotrain_v4_multiclass_dataset.py
  python prepare_cotrain_v4_multiclass_dataset.py --ratios 75:17:8 --n_empty 200
  python prepare_cotrain_v4_multiclass_dataset.py --dry_run

Label format written: CARLA-style "name h w l x y z yaw" (name first, 8 fields)
  — compatible with CustomDataset.get_label() second branch.
"""
import argparse
import pickle
import random
import shutil
from pathlib import Path
from typing import Optional

REAL_SRC    = Path("/fs/scratch/PAS2119/kitti_traffic_barrels/training")
SIM_SRC     = Path("/users/PAS2119/integin1212/carla_mcity/dataset_v4_clean_20k")
KITTI_SRC   = Path("/fs/scratch/PAS2119/kitti/training/velodyne")
KITTI_INFOS = Path("/fs/scratch/PAS2119/kitti/kitti_infos_train.pkl")
OUT_ROOT    = Path("/users/PAS2119/integin1212/carla_mcity/dataset_cotrain_v4_multiclass")
OPENPCDET_DATA_DIR = Path("/users/PAS2119/integin1212/OpenPCDet_mcity_clean/data")


def convert_real_label(line: str) -> Optional[str]:
    """KITTI-format real barrel label (15 fields) → CARLA format (name h w l x y z yaw)."""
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


def get_sim_empty_ids(label_dir: Path) -> list:
    return [f.stem for f in sorted(label_dir.glob("*.txt")) if not f.read_text().strip()]


def load_kitti_car_ped_infos(infos_path: Path) -> list:
    """Load KITTI infos, return only frames that contain Car or Pedestrian."""
    with open(infos_path, "rb") as f:
        infos = pickle.load(f)
    return [
        info for info in infos
        if any(n in ("Car", "Pedestrian") for n in info["annos"]["name"])
    ]


def box_to_carla_line(name: str, box: list) -> Optional[str]:
    """gt_boxes_lidar row [x,y,z,l,w,h,yaw] → CARLA label string."""
    if name not in ("Car", "Pedestrian"):
        return None
    x, y, z, l, w, h, yaw = box
    return f"{name} {h:.4f} {w:.4f} {l:.4f} {x:.4f} {y:.4f} {z:.4f} {yaw:.6f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratios", default="75:17:8",
                        help="sim_barrel:real_barrel:kitti (proportions, not hard counts)")
    parser.add_argument("--n_empty",        type=int,   default=200,
                        help="CARLA empty frames to include (FP suppression)")
    parser.add_argument("--real_holdout",   type=float, default=0.15,
                        help="Fraction of real frames reserved for val+test")
    parser.add_argument("--real_val_ratio", type=float, default=0.80,
                        help="Of the held-out real frames, fraction → val (rest → test)")
    parser.add_argument("--seed",           type=int,   default=42)
    parser.add_argument("--out_root",       default=str(OUT_ROOT))
    parser.add_argument("--dry_run",        action="store_true",
                        help="Print counts without copying any files")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out_root)

    r_sim, r_real, r_kitti = [int(x) for x in args.ratios.split(":")]

    # ── Real barrel frames ────────────────────────────────────────────────────
    real_valid = []
    for f in sorted((REAL_SRC / "label_2").glob("*.txt")):
        fid = f.stem
        lines = f.read_text().strip().splitlines()
        converted = [convert_real_label(l) for l in lines]
        converted = [l for l in converted if l]
        if converted and (REAL_SRC / "velodyne" / f"{fid}.bin").exists():
            real_valid.append(fid)
    rng.shuffle(real_valid)
    print(f"[Real barrel] valid frames: {len(real_valid)}")

    n_holdout    = max(50, int(len(real_valid) * args.real_holdout))
    n_real_train = len(real_valid) - n_holdout
    n_real_val   = max(1, int(n_holdout * args.real_val_ratio))
    n_real_test  = n_holdout - n_real_val

    real_train_ids = sorted(real_valid[:n_real_train])
    real_val_ids   = sorted(real_valid[n_real_train : n_real_train + n_real_val])
    real_test_ids  = sorted(real_valid[n_real_train + n_real_val :])
    print(f"  train={len(real_train_ids)}  val={len(real_val_ids)}  test={len(real_test_ids)}")

    # ── Derive sim and kitti counts from ratios ───────────────────────────────
    n_sim_target   = int(n_real_train * r_sim   / r_real)
    n_kitti_target = int(n_real_train * r_kitti / r_real)
    print(f"\n[Ratios {r_sim}:{r_real}:{r_kitti}]")
    print(f"  sim_barrel target : {n_sim_target}")
    print(f"  real_barrel       : {n_real_train}")
    print(f"  kitti target      : {n_kitti_target}")

    # ── CARLA barrel frames ───────────────────────────────────────────────────
    all_sim_barrel = get_sim_barrel_ids(SIM_SRC / "labels")
    rng.shuffle(all_sim_barrel)
    sim_barrel_ids = sorted(all_sim_barrel[:n_sim_target])
    print(f"\n[CARLA barrel] available={len(all_sim_barrel)}  using={len(sim_barrel_ids)}")

    # ── CARLA empty frames ────────────────────────────────────────────────────
    all_sim_empty = get_sim_empty_ids(SIM_SRC / "labels")
    rng.shuffle(all_sim_empty)
    sim_empty_ids = sorted(all_sim_empty[:args.n_empty])
    print(f"[CARLA empty]  available={len(all_sim_empty)}  using={len(sim_empty_ids)}")

    # ── KITTI Car/Ped frames ──────────────────────────────────────────────────
    all_kitti = load_kitti_car_ped_infos(KITTI_INFOS)
    rng.shuffle(all_kitti)
    kitti_infos = all_kitti[:n_kitti_target]
    print(f"[KITTI Car/Ped] available={len(all_kitti)}  using={len(kitti_infos)}")

    # ── Summary ───────────────────────────────────────────────────────────────
    n_train = len(sim_barrel_ids) + len(real_train_ids) + len(kitti_infos) + len(sim_empty_ids)
    print(f"\n[Train composition] total={n_train}")
    for label, count in [
        ("sim_barrel", len(sim_barrel_ids)),
        ("real_barrel", len(real_train_ids)),
        ("kitti_car_ped", len(kitti_infos)),
        ("sim_empty", len(sim_empty_ids)),
    ]:
        print(f"  {label:15s}: {count:5d}  ({100*count/n_train:.1f}%)")
    print(f"  val  (real only): {len(real_val_ids)}")
    print(f"  test (real only): {len(real_test_ids)}")

    if args.dry_run:
        print("\n[dry_run] No files written.")
        return

    # ── Create output dirs ────────────────────────────────────────────────────
    for d in ("velodyne", "labels", "ImageSets"):
        (out / d).mkdir(parents=True, exist_ok=True)

    # ── Copy helpers ──────────────────────────────────────────────────────────
    def copy_real(fid):
        new_id = f"real_{fid}"
        shutil.copy(REAL_SRC / "velodyne" / f"{fid}.bin",
                    out / "velodyne" / f"{new_id}.bin")
        lines = (REAL_SRC / "label_2" / f"{fid}.txt").read_text().strip().splitlines()
        lbl = [convert_real_label(l) for l in lines if convert_real_label(l)]
        (out / "labels" / f"{new_id}.txt").write_text("\n".join(lbl))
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

    def copy_kitti(info, idx):
        new_id = f"kitti_{idx:06d}"
        lidar_idx = info["point_cloud"]["lidar_idx"]
        shutil.copy(KITTI_SRC / f"{lidar_idx}.bin",
                    out / "velodyne" / f"{new_id}.bin")
        names = info["annos"]["name"]
        boxes = info["annos"]["gt_boxes_lidar"]
        lbl_lines = [
            box_to_carla_line(n, b.tolist())
            for n, b in zip(names, boxes)
            if box_to_carla_line(n, b.tolist()) is not None
        ]
        (out / "labels" / f"{new_id}.txt").write_text("\n".join(lbl_lines))
        return new_id

    print("\nCopying real barrel frames...")
    real_train_new = [copy_real(fid) for fid in real_train_ids]
    real_val_new   = [copy_real(fid) for fid in real_val_ids]
    real_test_new  = [copy_real(fid) for fid in real_test_ids]

    print("Copying CARLA barrel frames...")
    sim_barrel_new = [copy_sim_barrel(fid) for fid in sim_barrel_ids]

    print("Copying CARLA empty frames...")
    sim_empty_new = [copy_sim_empty(fid) for fid in sim_empty_ids]

    print("Copying KITTI Car/Ped frames...")
    kitti_new = [copy_kitti(info, i) for i, info in enumerate(kitti_infos)]

    # ── ImageSets ─────────────────────────────────────────────────────────────
    train_ids = sorted(real_train_new + sim_barrel_new + sim_empty_new + kitti_new)
    val_ids   = sorted(real_val_new)
    test_ids  = sorted(real_test_new)

    (out / "ImageSets" / "train.txt").write_text("\n".join(train_ids))
    (out / "ImageSets" / "val.txt").write_text("\n".join(val_ids))
    (out / "ImageSets" / "test.txt").write_text("\n".join(test_ids))

    symlink = OPENPCDET_DATA_DIR / "cotrain_v4_multiclass"
    print(f"\n[Done] {out}")
    print(f"\nNext steps:")
    print(f"  1. Create symlink:")
    print(f"     ln -s {out} {symlink}")
    print(f"  2. Generate infos + dbinfos:")
    print(f"     cd tools && python process_tools/create_custom_infos_from_cfg.py \\")
    print(f"         --cfg_file ../cfgs/dataset_configs/mcity_cotrain_v4_multiclass.yaml")
    print(f"  3. Train:")
    print(f"     python train.py --cfg_file ../cfgs/custom_models/pointpillar_mcity_cotrain_v4_multiclass.yaml \\")
    print(f"         --extra_tag cotrain_v4_multiclass_75_17_8")


if __name__ == "__main__":
    main()
