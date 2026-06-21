#!/usr/bin/env python3
"""
LiDAR prediction → GPS coordinate converter.

Takes per-frame barrel predictions (from infer_custom.py txt output) and
per-frame ego pose supplements (same JSON format as generate_pseudo_labels_gps.py),
then converts each predicted barrel center from LiDAR sensor frame to absolute
GPS coordinates (WGS-84 lat/lon).

Output:
  - barrel_gps.yaml   : list of unique barrel GPS positions (for generate_pseudo_labels_gps.py)
  - barrel_gps.json   : same, for CARLA spawning
  - per_frame.json    : per-frame detection list (for debugging)

Usage:
    python lidar_pred_to_gps.py \
        --pred_dir   output/v6_e80_test_thresh03/txt \
        --supp_dir   /path/to/ego_pose_jsons \
        --out_dir    output/barrel_gps_from_competition \
        --score_thresh 0.3 \
        --class_name Barrel \
        --lidar_z    2.01 \
        --cluster_radius 1.5

CARLA spawning (optional, requires carla Python package):
    python lidar_pred_to_gps.py ... --to_carla --carla_host localhost --carla_port 2000
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml


# ══════════════════════════════════════════════════════════════════
#  WGS-84 constants
# ══════════════════════════════════════════════════════════════════
_WGS84_A  = 6378137.0
_WGS84_F  = 1 / 298.257223563
_WGS84_B  = _WGS84_A * (1 - _WGS84_F)
_WGS84_E2 = 1 - (_WGS84_B / _WGS84_A) ** 2


# ══════════════════════════════════════════════════════════════════
#  Forward transforms (from generate_pseudo_labels_gps.py)
# ══════════════════════════════════════════════════════════════════

def _geodetic_to_ecef(lat_d, lon_d, alt_m):
    lat_r = math.radians(lat_d)
    lon_r = math.radians(lon_d)
    N = _WGS84_A / math.sqrt(1 - _WGS84_E2 * math.sin(lat_r) ** 2)
    x = (N + alt_m) * math.cos(lat_r) * math.cos(lon_r)
    y = (N + alt_m) * math.cos(lat_r) * math.sin(lon_r)
    z = (N * (1 - _WGS84_E2) + alt_m) * math.sin(lat_r)
    return x, y, z


# ══════════════════════════════════════════════════════════════════
#  Inverse transforms (new)
# ══════════════════════════════════════════════════════════════════

def lidar_to_enu(x_lidar, y_lidar, z_lidar, ego_yaw_deg, lidar_z_offset):
    """
    LiDAR sensor frame → ENU relative to ego.

    Inverse of enu_to_lidar() in generate_pseudo_labels_gps.py.
    Rotation matrix is orthogonal so inverse = transpose.

    LiDAR frame: x=forward, y=left, z=up (OpenPCDet convention).
    Ego yaw: degrees clockwise from North (GPS/IMU standard).
    """
    yaw_r = math.radians(ego_yaw_deg)
    sin_y = math.sin(yaw_r)
    cos_y = math.cos(yaw_r)

    # Undo z offset
    z_body = z_lidar + lidar_z_offset

    # Inverse rotation: R^T where R = [[sin, cos], [-cos, sin]]
    east  =  sin_y * x_lidar - cos_y * y_lidar
    north =  cos_y * x_lidar + sin_y * y_lidar
    up    =  z_body

    return east, north, up


def enu_to_geodetic(east, north, up, lat0, lon0, alt0):
    """
    ENU relative to origin (lat0,lon0,alt0) → absolute WGS-84 (lat, lon, alt).

    Inverse of geodetic_to_enu().
    """
    lat0_r = math.radians(lat0)
    lon0_r = math.radians(lon0)
    sl, cl = math.sin(lat0_r), math.cos(lat0_r)
    sp, cp = math.sin(lon0_r), math.cos(lon0_r)

    # ENU → ECEF delta  (R^T of the ECEF→ENU rotation)
    dx = -sp * east - sl * cp * north + cl * cp * up
    dy =  cp * east - sl * sp * north + cl * sp * up
    dz =              cl       * north + sl      * up

    # Add origin ECEF
    x0, y0, z0 = _geodetic_to_ecef(lat0, lon0, alt0)
    x, y, z = x0 + dx, y0 + dy, z0 + dz

    # ECEF → geodetic (Bowring iterative, converges in <5 iterations)
    p = math.sqrt(x ** 2 + y ** 2)
    lon_r = math.atan2(y, x)
    lat_r = math.atan2(z, p * (1 - _WGS84_E2))
    for _ in range(10):
        N = _WGS84_A / math.sqrt(1 - _WGS84_E2 * math.sin(lat_r) ** 2)
        lat_new = math.atan2(z + _WGS84_E2 * N * math.sin(lat_r), p)
        if abs(lat_new - lat_r) < 1e-12:
            lat_r = lat_new
            break
        lat_r = lat_new

    N = _WGS84_A / math.sqrt(1 - _WGS84_E2 * math.sin(lat_r) ** 2)
    if abs(math.cos(lat_r)) > 1e-10:
        alt = p / math.cos(lat_r) - N
    else:
        alt = abs(z) / math.sin(lat_r) - N * (1 - _WGS84_E2)

    return math.degrees(lat_r), math.degrees(lon_r), alt


def lidar_pred_to_gps(x, y, z, ego, lidar_z_offset):
    """Full pipeline: LiDAR xyz → GPS (lat, lon, alt)."""
    east, north, up = lidar_to_enu(x, y, z, ego["yaw"], lidar_z_offset)
    lat, lon, alt = enu_to_geodetic(
        east, north, up,
        ego["lat"], ego["lon"], ego["alt"]
    )
    return lat, lon, alt


# ══════════════════════════════════════════════════════════════════
#  CARLA GPS → world coordinate mapping (optional)
# ══════════════════════════════════════════════════════════════════

def gps_list_to_carla_world(barrel_gps_list, host="localhost", port=2000):
    """
    Convert GPS coordinates to CARLA world (x, y, z) using the map's georeference.
    Requires carla Python package and a running CARLA server.

    Returns list of (carla_x, carla_y, carla_z) tuples.
    """
    try:
        import carla
    except ImportError:
        raise ImportError(
            "carla package not found. "
            "Add CARLA PythonAPI to PYTHONPATH before using --to_carla."
        )

    client = carla.Client(host, port)
    client.set_timeout(10.0)
    world = client.get_world()
    cmap  = world.get_map()

    results = []
    for brl in barrel_gps_list:
        geo = carla.GeoLocation(
            latitude=brl["lat"],
            longitude=brl["lon"],
            altitude=brl.get("alt", 0.0),
        )
        loc = cmap.convert_to_world(geo)
        results.append({
            "lat": brl["lat"],
            "lon": brl["lon"],
            "alt": brl.get("alt", 0.0),
            "carla_x": loc.x,
            "carla_y": loc.y,
            "carla_z": loc.z,
        })
        print(f"  GPS ({brl['lat']:.6f}, {brl['lon']:.6f}) "
              f"→ CARLA ({loc.x:.2f}, {loc.y:.2f}, {loc.z:.2f})")

    return results


# ══════════════════════════════════════════════════════════════════
#  Clustering: merge nearby GPS detections into one barrel position
# ══════════════════════════════════════════════════════════════════

def haversine_m(lat1, lon1, lat2, lon2):
    """Approximate distance in metres between two GPS points."""
    R = 6371000.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + \
        math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * \
        math.sin(dlon / 2) ** 2
    return R * 2 * math.asin(math.sqrt(a))


def cluster_gps_points(points, radius_m):
    """
    Greedy clustering: merge GPS points within radius_m of each other.
    Returns list of cluster centroids {lat, lon, alt, count, score_avg}.
    """
    remaining = list(points)
    clusters  = []

    while remaining:
        seed = remaining.pop(0)
        members = [seed]
        survivors = []
        for p in remaining:
            if haversine_m(seed["lat"], seed["lon"], p["lat"], p["lon"]) <= radius_m:
                members.append(p)
            else:
                survivors.append(p)
        remaining = survivors

        centroid = {
            "lat":       sum(m["lat"] for m in members) / len(members),
            "lon":       sum(m["lon"] for m in members) / len(members),
            "alt":       sum(m["alt"] for m in members) / len(members),
            "count":     len(members),
            "score_avg": sum(m["score"] for m in members) / len(members),
        }
        clusters.append(centroid)

    return sorted(clusters, key=lambda c: -c["count"])


# ══════════════════════════════════════════════════════════════════
#  I/O helpers
# ══════════════════════════════════════════════════════════════════

def load_ego(supp_dir, frame_id):
    supp_dir = Path(supp_dir)
    candidates = list(supp_dir.glob(f"*{frame_id}.json"))
    if not candidates:
        return None
    with open(candidates[0]) as f:
        data = json.load(f)
    return {
        "lat": float(data["latitude"]),
        "lon": float(data["longitude"]),
        "alt": float(data.get("altitude", 0.0)),
        "yaw": float(data["yaw"]),
    }


def load_preds(pred_path, class_name, score_thresh):
    preds = []
    if not pred_path.exists():
        return preds
    with open(pred_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 9:
                continue
            name  = parts[0]
            score = float(parts[1])
            if name != class_name or score < score_thresh:
                continue
            x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
            preds.append({"x": x, "y": y, "z": z, "score": score})
    return preds


# ══════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Convert per-frame LiDAR barrel predictions to GPS coordinates."
    )
    parser.add_argument("--pred_dir",      required=True,
                        help="Directory of infer_custom.py txt predictions")
    parser.add_argument("--supp_dir",      required=True,
                        help="Directory of per-frame ego pose JSON files")
    parser.add_argument("--out_dir",       required=True,
                        help="Output directory")
    parser.add_argument("--score_thresh",  type=float, default=0.3)
    parser.add_argument("--class_name",    default="Barrel")
    parser.add_argument("--lidar_z",       type=float, default=2.01,
                        help="LiDAR height above vehicle origin (m)")
    parser.add_argument("--cluster_radius", type=float, default=1.5,
                        help="Merge GPS detections within this distance (m)")
    parser.add_argument("--min_count",     type=int, default=1,
                        help="Min number of detections to keep a cluster")
    parser.add_argument("--to_carla",      action="store_true",
                        help="Also convert to CARLA world coordinates")
    parser.add_argument("--carla_host",    default="localhost")
    parser.add_argument("--carla_port",    type=int, default=2000)
    args = parser.parse_args()

    pred_dir = Path(args.pred_dir)
    out_dir  = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_files = sorted(pred_dir.glob("*.txt"))
    print(f"[입력] 예측 프레임: {len(pred_files)}개  score_thresh={args.score_thresh}")

    all_gps_points = []
    per_frame = {}
    skipped   = 0

    for pred_path in pred_files:
        frame_id = pred_path.stem
        ego = load_ego(args.supp_dir, frame_id)
        if ego is None:
            skipped += 1
            continue

        preds = load_preds(pred_path, args.class_name, args.score_thresh)
        frame_gps = []

        for p in preds:
            lat, lon, alt = lidar_pred_to_gps(
                p["x"], p["y"], p["z"], ego, args.lidar_z
            )
            gps_pt = {"lat": lat, "lon": lon, "alt": alt, "score": p["score"]}
            all_gps_points.append(gps_pt)
            frame_gps.append({**gps_pt,
                               "lidar_x": p["x"], "lidar_y": p["y"], "lidar_z": p["z"]})

        per_frame[frame_id] = frame_gps

    print(f"[변환] 총 {len(all_gps_points)}개 GPS 포인트  (ego 없어서 스킵: {skipped})")

    # ── Cluster nearby detections ─────────────────────────────────
    clusters = cluster_gps_points(all_gps_points, args.cluster_radius)
    clusters = [c for c in clusters if c["count"] >= args.min_count]
    print(f"[클러스터링] radius={args.cluster_radius}m → {len(clusters)}개 배럴 위치")
    for i, c in enumerate(clusters):
        print(f"  barrel_{i:02d}  lat={c['lat']:.7f}  lon={c['lon']:.7f}"
              f"  count={c['count']}  score_avg={c['score_avg']:.3f}")

    # ── Save barrel_gps.yaml (for generate_pseudo_labels_gps.py) ──
    barrel_yaml = {
        "barrels": [
            {"lat": c["lat"], "lon": c["lon"], "alt": c["alt"]}
            for c in clusters
        ]
    }
    yaml_path = out_dir / "barrel_gps.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(barrel_yaml, f, default_flow_style=False)
    print(f"[저장] {yaml_path}")

    # ── Save barrel_gps.json (for CARLA / debugging) ──────────────
    json_path = out_dir / "barrel_gps.json"
    with open(json_path, "w") as f:
        json.dump({"clusters": clusters, "all_points": all_gps_points}, f, indent=2)
    print(f"[저장] {json_path}")

    # ── Save per_frame.json ────────────────────────────────────────
    pf_path = out_dir / "per_frame.json"
    with open(pf_path, "w") as f:
        json.dump(per_frame, f, indent=2)
    print(f"[저장] {pf_path}")

    # ── Optional: convert to CARLA world coordinates ───────────────
    if args.to_carla:
        print("\n[CARLA] GPS → CARLA world 좌표 변환 중...")
        carla_results = gps_list_to_carla_world(
            barrel_yaml["barrels"],
            host=args.carla_host,
            port=args.carla_port,
        )
        carla_path = out_dir / "barrel_carla_world.json"
        with open(carla_path, "w") as f:
            json.dump(carla_results, f, indent=2)
        print(f"[저장] {carla_path}")

        # Print as FIXED_BARREL_SITES format for collect_carla_barrels.py
        print("\n[collect_carla_barrels.py 에 추가할 FIXED_BARREL_SITES 항목]")
        print("FIXED_BARREL_SITES = [")
        for r in carla_results:
            print(f"    [({r['carla_x']:.3f}, {r['carla_y']:.3f}, 0.0)],  "
                  f"# lat={r['lat']:.7f} lon={r['lon']:.7f}")
        print("]")

    print("\n완료.")


if __name__ == "__main__":
    main()
