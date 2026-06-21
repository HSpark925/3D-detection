#!/usr/bin/env python3
"""
Co-training 데이터셋 준비:
  1. 실제 데이터 (kitti_traffic_barrels) → CustomDataset 포맷 변환 (원본 불변)
  2. Sim 배럴전용 프레임 필터링
  3. train: sim 3000 + real 75  (40:1)
     val  : 나머지 real 프레임 전부 (real-only evaluation)
"""
import argparse
import random
import shutil
from pathlib import Path

REAL_SRC = Path("/fs/scratch/PAS2119/kitti_traffic_barrels/training")
SIM_SRC  = Path("/users/PAS2119/integin1212/carla_mcity/dataset_v4_clean_20k")
OUT_ROOT = Path("/users/PAS2119/integin1212/carla_mcity/dataset_cotrain_v4_real")


def convert_kitti_label(line: str):
    """KITTI(15 fields) → CustomDataset: Barrel h w l x y z yaw"""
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim_ratio",  type=int,   default=40,
                        help="sim:real ratio for train split (default 40)")
    parser.add_argument("--seed",       type=int,   default=42)
    parser.add_argument("--out_root",   type=str,   default=str(OUT_ROOT))
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out_root)

    for d in ["velodyne", "labels", "ImageSets"]:
        (out / d).mkdir(parents=True, exist_ok=True)

    # ── 실제 데이터 변환 가능한 프레임 ────────────────────────────
    real_valid = []
    for f in sorted((REAL_SRC / "label_2").glob("*.txt")):
        fid   = f.stem
        lines = f.read_text().strip().splitlines()
        converted = [convert_kitti_label(l) for l in lines]
        converted = [l for l in converted if l]
        if converted and (REAL_SRC / "velodyne" / f"{fid}.bin").exists():
            real_valid.append(fid)

    print(f"[실제 데이터] 유효 프레임: {len(real_valid)}")

    # ── sim:real 비율로 real train 샘플 수 결정 ────────────────────
    sim_barrel_ids = get_sim_barrel_frames(SIM_SRC / "labels")
    n_sim          = len(sim_barrel_ids)
    n_real_train   = max(1, n_sim // args.sim_ratio)
    n_real_train   = min(n_real_train, len(real_valid))

    rng.shuffle(real_valid)
    real_train_ids = sorted(real_valid[:n_real_train])
    real_val_ids   = sorted(real_valid[n_real_train:])   # 나머지 전부 val

    print(f"  → real train: {len(real_train_ids)}  real val: {len(real_val_ids)}")
    print(f"  → sim  train: {n_sim}")
    print(f"  → 실제 비율 sim:real = {n_sim}:{len(real_train_ids)}")

    # ── 실제 데이터 복사 + 변환 (real_ 프리픽스) ───────────────────
    def copy_real(fid: str) -> str:
        new_id = f"real_{fid}"
        shutil.copy(REAL_SRC / "velodyne" / f"{fid}.bin",
                    out / "velodyne" / f"{new_id}.bin")
        lines   = (REAL_SRC / "label_2" / f"{fid}.txt").read_text().strip().splitlines()
        out_lbl = [convert_kitti_label(l) for l in lines if convert_kitti_label(l)]
        (out / "labels" / f"{new_id}.txt").write_text("\n".join(out_lbl))
        return new_id

    real_train_new = [copy_real(fid) for fid in real_train_ids]
    real_val_new   = [copy_real(fid) for fid in real_val_ids]

    # ── Sim 배럴 전용 프레임 복사 (sim_ 프리픽스, train만) ─────────
    sim_train_new = []
    for fid in sim_barrel_ids:
        new_id = f"sim_{fid}"
        shutil.copy(SIM_SRC / "velodyne" / f"{fid}.bin",
                    out / "velodyne" / f"{new_id}.bin")
        shutil.copy(SIM_SRC / "labels"   / f"{fid}.txt",
                    out / "labels"   / f"{new_id}.txt")
        sim_train_new.append(new_id)

    # ── ImageSets 저장 ─────────────────────────────────────────────
    train_ids = sorted(real_train_new + sim_train_new)
    val_ids   = sorted(real_val_new)

    (out / "ImageSets" / "train.txt").write_text("\n".join(train_ids))
    (out / "ImageSets" / "val.txt").write_text("\n".join(val_ids))

    # ── 검증: bbox 치수 일치 확인 ─────────────────────────────────
    print("\n[검증] barrel bbox 치수 샘플 확인...")
    sample_real = (out / "labels" / f"real_{real_train_ids[0]}.txt").read_text().splitlines()[0].split()
    print(f"  real  h={sample_real[1]} w={sample_real[2]} l={sample_real[3]} z={sample_real[6]}")
    sample_sim_id = sim_barrel_ids[0]
    sample_sim  = (out / "labels" / f"sim_{sample_sim_id}.txt").read_text().splitlines()[0].split()
    print(f"  sim   h={sample_sim[1]} w={sample_sim[2]} l={sample_sim[3]} z={sample_sim[6]}")

    print(f"\n[완료] {out}")
    print(f"  train: {len(train_ids)} (real={len(real_train_new)}, sim={len(sim_train_new)})")
    print(f"  val  : {len(val_ids)}  (real-only)")


if __name__ == "__main__":
    main()
