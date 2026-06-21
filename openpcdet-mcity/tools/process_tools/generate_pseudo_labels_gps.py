#!/usr/bin/env python3
"""
Workflow B: GPS-based pseudo-label generation for real LiDAR frames.

Converts known barrel GPS coordinates + ego GPS/yaw/LiDAR extrinsics
into OpenPCDet CustomDataset 3D bounding box labels.

Does NOT modify any existing pipeline (Workflow A).

Usage:
    python generate_pseudo_labels_gps.py \
        --barrel_cfg    cfgs/pseudo_label/mcity_barrels.yaml \
        --supplements   /path/to/supplements/ \
        --lidar_dir     /path/to/velodyne/ \
        --out_dir       /path/to/output_dataset/ \
        --lidar_extrinsic_z 2.01

Output dataset layout (CustomDataset format):
    out_dir/
      velodyne/   symlink or copy of .bin files
      labels/     generated pseudo-label .txt files
      ImageSets/  train.txt / val.txt
"""

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import yaml

# ── Barrel physical dimensions (matches anchor config) ────────────
BARREL_H = 1.20
BARREL_W = 0.80
BARREL_L = 0.80


# ══════════════════════════════════════════════════════════════════
#  Coordinate transforms
# ══════════════════════════════════════════════════════════════════

def geodetic_to_enu(lat, lon, alt, lat0, lon0, alt0):
    """
    WGS-84 geodetic → local East-North-Up (ENU) relative to origin (lat0,lon0,alt0).
    Returns (east_m, north_m, up_m).
    """
    a  = 6378137.0          # WGS-84 semi-major axis
    f  = 1 / 298.257223563
    b  = a * (1 - f)
    e2 = 1 - (b / a) ** 2

    def geodetic_to_ecef(lat_d, lon_d, alt_m):
        lat_r = math.radians(lat_d)
        lon_r = math.radians(lon_d)
        N = a / math.sqrt(1 - e2 * math.sin(lat_r) ** 2)
        x = (N + alt_m) * math.cos(lat_r) * math.cos(lon_r)
        y = (N + alt_m) * math.cos(lat_r) * math.sin(lon_r)
        z = (N * (1 - e2) + alt_m) * math.sin(lat_r)
        return x, y, z

    xb, yb, zb = geodetic_to_ecef(lat,  lon,  alt)
    x0, y0, z0 = geodetic_to_ecef(lat0, lon0, alt0)
    dx, dy, dz = xb - x0, yb - y0, zb - z0

    lat0_r = math.radians(lat0)
    lon0_r = math.radians(lon0)
    sl, cl = math.sin(lat0_r), math.cos(lat0_r)
    sp, cp = math.sin(lon0_r), math.cos(lon0_r)

    east  = -sp * dx + cp * dy
    north = -sl * cp * dx - sl * sp * dy + cl * dz
    up    =  cl * cp * dx + cl * sp * dy + sl * dz
    return east, north, up


def enu_to_lidar(east, north, up, ego_yaw_deg, lidar_z_offset):
    """
    ENU relative vector → LiDAR sensor frame.

    Ego yaw convention: degrees, clockwise from North (GPS/IMU standard).
      yaw=0   → facing North  (+y ENU)
      yaw=90  → facing East   (+x ENU)
      yaw=270 → facing West   (-x ENU)

    LiDAR frame: x=forward, y=left, z=up (OpenPCDet convention).
    LiDAR is mounted lidar_z_offset metres above vehicle origin.
    """
    # ENU → ego body frame (x=forward, y=left)
    yaw_r = math.radians(ego_yaw_deg)
    # forward unit vector in ENU: (sin(yaw), cos(yaw))
    fwd_e =  math.sin(yaw_r)
    fwd_n =  math.cos(yaw_r)
    # left unit vector in ENU: (-cos(yaw), sin(yaw))
    lft_e = -math.cos(yaw_r)
    lft_n =  math.sin(yaw_r)

    x_body = fwd_e * east + fwd_n * north   # forward
    y_body = lft_e * east + lft_n * north   # left
    z_body = up                              # up (ENU up = body up)

    # LiDAR frame: shifted down by lidar_z_offset
    x_lidar = x_body
    y_lidar = y_body
    z_lidar = z_body - lidar_z_offset

    return x_lidar, y_lidar, z_lidar


def barrel_z_center(lidar_z_offset):
    """z_center of barrel bottom sitting on ground, in LiDAR frame."""
    return -lidar_z_offset + BARREL_H / 2.0


# ══════════════════════════════════════════════════════════════════
#  Supplement JSON reader
# ══════════════════════════════════════════════════════════════════

def load_supplement(supp_path: Path) -> dict:
    """
    Reads ego GPS/yaw from supplement JSON.
    Expected keys: latitude, longitude, altitude, yaw
    """
    with open(supp_path) as f:
        data = json.load(f)
    return {
        "lat": float(data["latitude"]),
        "lon": float(data["longitude"]),
        "alt": float(data.get("altitude", 0.0)),
        "yaw": float(data["yaw"]),   # degrees, clockwise from North
    }


# ══════════════════════════════════════════════════════════════════
#  Label generation
# ══════════════════════════════════════════════════════════════════

def generate_label(barrels_gps: list, ego: dict,
                   lidar_z_offset: float,
                   max_dist: float = 80.0,
                   min_dist: float = 1.0) -> list[str]:
    """
    Generate OpenPCDet label lines for one frame.
    barrels_gps: [{'lat':..,'lon':..,'alt':..}, ...]
    Returns list of label strings: "Barrel h w l x y z yaw"
    """
    lines = []
    cz = barrel_z_center(lidar_z_offset)

    for brl in barrels_gps:
        east, north, up = geodetic_to_enu(
            brl["lat"], brl["lon"], brl.get("alt", ego["alt"]),
            ego["lat"], ego["lon"], ego["alt"]
        )
        x, y, z = enu_to_lidar(east, north, up,
                                ego["yaw"], lidar_z_offset)
        # use fixed z_center (barrel bottom on ground)
        z = cz
        dist = math.hypot(x, y)
        if dist < min_dist or dist > max_dist:
            continue
        # barrels are cylindrical → yaw doesn't matter, use 0
        lines.append(
            f"Barrel {BARREL_H:.4f} {BARREL_W:.4f} {BARREL_L:.4f} "
            f"{x:.4f} {y:.4f} {z:.4f} 0.0000"
        )
    return lines


# ══════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Generate pseudo-labels from barrel GPS + ego GPS/yaw."
    )
    parser.add_argument("--barrel_cfg",   required=True,
                        help="YAML file listing barrel GPS coordinates")
    parser.add_argument("--supplements",  required=True,
                        help="Directory of per-frame ego GPS JSON files "
                             "(named <frame_id>.json or rosbag2-*_<frame_id>.json)")
    parser.add_argument("--lidar_dir",    required=True,
                        help="Directory of .bin point cloud files")
    parser.add_argument("--out_dir",      required=True,
                        help="Output CustomDataset root directory")
    parser.add_argument("--lidar_extrinsic_z", type=float, default=2.01,
                        help="LiDAR height above vehicle origin (m)")
    parser.add_argument("--max_dist",     type=float, default=80.0,
                        help="Max barrel distance to include in label (m)")
    parser.add_argument("--val_ratio",    type=float, default=0.15)
    parser.add_argument("--seed",         type=int,   default=42)
    parser.add_argument("--copy_lidar",   action="store_true",
                        help="Copy .bin files instead of symlinking")
    args = parser.parse_args()

    # ── Load barrel GPS list ───────────────────────────────────────
    with open(args.barrel_cfg) as f:
        cfg = yaml.safe_load(f)
    barrels_gps = cfg["barrels"]   # list of {lat, lon, alt(optional)}
    print(f"[배럴 GPS] {len(barrels_gps)}개 로드")

    # ── Setup output dirs ─────────────────────────────────────────
    out = Path(args.out_dir)
    vel_out = out / "velodyne"
    lbl_out = out / "labels"
    img_out = out / "ImageSets"
    for d in [vel_out, lbl_out, img_out]:
        d.mkdir(parents=True, exist_ok=True)

    lidar_dir = Path(args.lidar_dir)
    supp_dir  = Path(args.supplements)

    # ── Match .bin files to supplement JSONs ──────────────────────
    bin_files = sorted(lidar_dir.glob("*.bin"))
    print(f"[LiDAR] {len(bin_files)}개 프레임")

    saved_ids = []
    skipped   = 0

    for bin_path in bin_files:
        frame_id = bin_path.stem

        # Find matching supplement (handles rosbag2-*_XXXXXX.json naming)
        supp_candidates = list(supp_dir.glob(f"*{frame_id}.json"))
        if not supp_candidates:
            skipped += 1
            continue
        supp_path = supp_candidates[0]

        ego = load_supplement(supp_path)
        label_lines = generate_label(
            barrels_gps, ego,
            lidar_z_offset=args.lidar_extrinsic_z,
            max_dist=args.max_dist,
        )

        # Copy or symlink .bin
        dst_bin = vel_out / f"{frame_id}.bin"
        if not dst_bin.exists():
            if args.copy_lidar:
                shutil.copy(bin_path, dst_bin)
            else:
                dst_bin.symlink_to(bin_path.resolve())

        # Write label (empty file if no barrels in range)
        (lbl_out / f"{frame_id}.txt").write_text(
            "\n".join(label_lines) + ("\n" if label_lines else "")
        )
        saved_ids.append(frame_id)

    print(f"[완료] {len(saved_ids)}프레임 라벨 생성  (supplement 없어서 스킵: {skipped})")

    # ── Train/val split ───────────────────────────────────────────
    import random
    rng = random.Random(args.seed)
    ids = sorted(saved_ids)
    rng.shuffle(ids)
    n_val   = int(len(ids) * args.val_ratio)
    val_ids = sorted(ids[:n_val])
    trn_ids = sorted(ids[n_val:])
    (img_out / "train.txt").write_text("\n".join(trn_ids))
    (img_out / "val.txt").write_text("\n".join(val_ids))
    print(f"  train={len(trn_ids)}  val={len(val_ids)}")

    # ── Sanity check: print sample labels ─────────────────────────
    if saved_ids:
        sample = (lbl_out / f"{saved_ids[0]}.txt").read_text().strip()
        print(f"\n[샘플 라벨] {saved_ids[0]}:")
        print(sample if sample else "  (empty — no barrels in range)")


if __name__ == "__main__":
    main()
