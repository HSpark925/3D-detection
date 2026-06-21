#!/usr/bin/env python3
"""
CARLA 0.9.12 McityMap teleport + LiDAR pipeline test (no GUI, no keyboard).

Spawns one ego vehicle and one static.prop.barrel, then teleports the ego to a
configurable grid of poses around the barrel (front/left/right × 10/15/20 m),
collecting LiDAR frames at each pose.

Outputs
-------
  <out_dir>/velodyne/<pose>_f<N>.bin   float32 Nx4 (x,y,z,intensity)
  <out_dir>/poses/<pose>_f<N>.json     ego + LiDAR + barrel coords
  <out_dir>/labels/<pose>_f<N>.txt     KITTI/OpenPCDet barrel bbox in LiDAR frame

Usage
-----
  PYTHONPATH=/users/PAS2119/integin1212/carla_mcity/CARLA_0.9.12/PythonAPI/carla/dist/carla-0.9.12-py3.7-linux-x86_64.egg \\
  python tools/process_tools/test_mcity_teleport_collect.py \\
    --out_dir output/test_mcity_teleport \\
    --num_frames_per_pose 3

ParaView verification (after script finishes)
--------------------------------------------
  1. Open ParaView.
  2. File → Open → select any velodyne/*.bin file.
  3. In the "Open Data With" dialog choose "Raw Binary Files" (or use the
     ParaView "Point Cloud" reader if available).
  4. Set:
       Data Type  : float
       Dimensions : Nx4  (N = number of points; file size / 16)
       Byte order : Little Endian
     OR use the Python-based approach below.

  Quickest method — open ParaView Python shell (Tools → Python Shell):

      import numpy as np
      from paraview.simple import *
      pts = np.fromfile("/path/to/frame.bin", dtype="float32").reshape(-1, 4)
      src = TrivialProducer()
      from vtkmodules.vtkCommonDataModel import vtkPolyData
      from vtkmodules.vtkCommonCore import vtkPoints, vtkFloatArray
      pd = vtkPolyData()
      vp = vtkPoints()
      for row in pts[:, :3]:
          vp.InsertNextPoint(*row)
      pd.SetPoints(vp)
      src.GetClientSideObject().SetOutput(pd)
      src.UpdatePipeline()
      Show(src)
      ResetCamera()

  A barrel visible at 10-20 m produces a small but clear cylindrical cluster.
  If the cluster appears at the expected (x,y) from the pose JSON, the pipeline
  is working correctly.
"""

import argparse
import json
import math
import queue
import time
from pathlib import Path

import numpy as np

_EGG = (
    "/users/PAS2119/integin1212/carla_mcity/"
    "CARLA_0.9.12/PythonAPI/carla/dist/carla-0.9.12-py3.7-linux-x86_64.egg"
)

try:
    import carla
    _CARLA_ERR = None
except Exception as exc:
    carla = None
    _CARLA_ERR = exc


# ---------------------------------------------------------------------------
# Ground-truth barrel size — must match competition anchor config
# ---------------------------------------------------------------------------
BARREL_H = 1.20   # metres (height)
BARREL_W = 0.80   # metres (width  / y-extent)
BARREL_L = 0.80   # metres (length / x-extent)

# LiDAR blueprint attributes (64-ch Ouster-class)
LIDAR_ATTRS = {
    "channels":           "64",
    "range":              "50",
    "points_per_second":  "1300000",
    "rotation_frequency": "20",
    "upper_fov":          "10",
    "lower_fov":          "-30",
}

LIDAR_Z_ABOVE_EGO = 2.2   # sensor mount height above ego root (metres)
EGO_SPAWN_Z       = 2.0   # ego root z at teleport (metres above map z=0)

# Default barrel world position (open area; adjust if map geometry conflicts)
DEFAULT_BARREL = (200.0, 0.0, 0.5)

# ---------------------------------------------------------------------------
# Viewpoints: (label, angle_deg_from_barrel_in_world_XY)
# angle=0   → ego is in +X direction from barrel, yaw=180 (faces -X = barrel)
# angle=90  → ego is in +Y direction, yaw=-90  (faces -Y = barrel)
# angle=-90 → ego is in -Y direction, yaw=90   (faces +Y = barrel)
# ---------------------------------------------------------------------------
VIEWPOINTS = [
    ("front",       0.0),
    ("left",       90.0),
    ("right",     -90.0),
    ("front_left", 45.0),
    ("rear",      180.0),
    ("rear_right",-135.0),
]

DEFAULT_DISTANCES = [10.0, 15.0, 20.0]


# ---------------------------------------------------------------------------
# Transform math (mirrors collect_mcity_bbox_bin_20k.py for consistency)
# ---------------------------------------------------------------------------

def _deg(d):
    return math.radians(d)


def normalize_angle(rad):
    return math.atan2(math.sin(rad), math.cos(rad))


def carla_tf_to_matrix(tf):
    """carla.Transform → 4×4 homogeneous world matrix (float64)."""
    loc = tf.location
    rot = tf.rotation
    cy = math.cos(_deg(rot.yaw));   sy = math.sin(_deg(rot.yaw))
    cr = math.cos(_deg(rot.roll));  sr = math.sin(_deg(rot.roll))
    cp = math.cos(_deg(rot.pitch)); sp = math.sin(_deg(rot.pitch))
    m = np.identity(4)
    m[0, 3] = loc.x; m[1, 3] = loc.y; m[2, 3] = loc.z
    m[0, 0] = cp * cy;           m[0, 1] = cy * sp * sr - sy * cr; m[0, 2] = -cy * sp * cr - sy * sr
    m[1, 0] = sy * cp;           m[1, 1] = sy * sp * sr + cy * cr; m[1, 2] = -sy * sp * cr + cy * sr
    m[2, 0] = sp;                m[2, 1] = -cp * sr;               m[2, 2] = cp * cr
    return m


def world_to_sensor(loc_world, sensor_tf):
    """carla.Location (world) → [x,y,z,1] in sensor frame."""
    W = carla_tf_to_matrix(sensor_tf)
    p = np.array([loc_world.x, loc_world.y, loc_world.z, 1.0])
    return np.linalg.inv(W) @ p


def xform_loc(actor_tf, local_loc):
    """CARLA 0.9.12-safe local→world for a Location (handles None return)."""
    loc = carla.Location(x=local_loc.x, y=local_loc.y, z=local_loc.z)
    result = actor_tf.transform(loc)
    return loc if result is None else result


# ---------------------------------------------------------------------------
# Pose grid builder
# ---------------------------------------------------------------------------

def build_pose_grid(bx, by, bz, distances, viewpoints):
    """
    Returns list of (name, carla.Transform) for each (viewpoint, distance).
    Ego is placed at 'dist' metres from the barrel in the outward direction
    defined by angle_deg, facing back toward the barrel.
    """
    poses = []
    for dist in distances:
        for vp_name, angle_deg in viewpoints:
            rad = _deg(angle_deg)
            ex = bx + dist * math.cos(rad)
            ey = by + dist * math.sin(rad)
            # yaw so ego faces toward barrel (opposite of outward direction)
            yaw = angle_deg + 180.0
            if yaw > 180.0:
                yaw -= 360.0
            name = f"{vp_name}_{int(dist)}m"
            tf = carla.Transform(
                carla.Location(x=ex, y=ey, z=EGO_SPAWN_Z),
                carla.Rotation(yaw=yaw),
            )
            poses.append((name, tf))
    return poses


# ---------------------------------------------------------------------------
# Barrel bbox helper
# ---------------------------------------------------------------------------

def barrel_bbox_in_lidar(barrel_actor, lidar_tf):
    """
    Returns (h, w, l, x, y, z, yaw_rad) of overridden barrel bbox
    in the LiDAR sensor frame.
    """
    actor_tf  = barrel_actor.get_transform()
    bbox      = barrel_actor.bounding_box

    # World center of raw CARLA bbox
    center_w  = xform_loc(actor_tf, bbox.location)

    # Shift z so box bottom stays at ground after height override
    raw_h     = bbox.extent.z * 2.0
    dz        = (BARREL_H - raw_h) / 2.0
    center_w_adj = carla.Location(x=center_w.x, y=center_w.y, z=center_w.z + dz)

    # LiDAR-frame center
    c = world_to_sensor(center_w_adj, lidar_tf)

    # Yaw of barrel relative to LiDAR heading
    yaw_lid = normalize_angle(
        _deg(actor_tf.rotation.yaw - lidar_tf.rotation.yaw)
    )

    return BARREL_H, BARREL_W, BARREL_L, float(c[0]), float(c[1]), float(c[2]), yaw_lid


# ---------------------------------------------------------------------------
# Queue helpers
# ---------------------------------------------------------------------------

def drain(q):
    while True:
        try:
            q.get_nowait()
        except queue.Empty:
            break


def get_frame(q, timeout=8.0):
    return q.get(timeout=timeout)


# ---------------------------------------------------------------------------
# Main run
# ---------------------------------------------------------------------------

def run(args):
    if carla is None:
        raise SystemExit(
            f"Cannot import carla: {_CARLA_ERR}\n"
            f"Set PYTHONPATH to the CARLA egg:\n  PYTHONPATH={_EGG}"
        )

    out       = Path(args.out_dir)
    vel_dir   = out / "velodyne"
    pose_dir  = out / "poses"
    label_dir = out / "labels"
    for d in (vel_dir, pose_dir, label_dir):
        d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Connect
    # ------------------------------------------------------------------
    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    print(f"\n[CARLA] Connected.  Server version: {client.get_server_version()}")

    world = client.load_world(args.map)
    print(f"[CARLA] Map loaded : {world.get_map().name}")

    # Print a few map spawn points so user knows valid z-values
    spawn_pts = world.get_map().get_spawn_points()
    if spawn_pts:
        print(f"[MAP]   {len(spawn_pts)} spawn points available. "
              f"First 3: {[(f'({p.location.x:.1f},{p.location.y:.1f},{p.location.z:.1f})') for p in spawn_pts[:3]]}")
    else:
        print("[MAP]   No spawn points found (static map). Using manual coords.")

    # ------------------------------------------------------------------
    # Synchronous mode
    # ------------------------------------------------------------------
    orig_settings = world.get_settings()
    sync_settings = world.get_settings()
    sync_settings.synchronous_mode = True
    sync_settings.fixed_delta_seconds = 0.05
    world.apply_settings(sync_settings)
    world.tick()

    actors_to_destroy = []
    lidar_sensor = None
    lidar_q = queue.Queue()

    try:
        bp_lib = world.get_blueprint_library()

        # --------------------------------------------------------------
        # Spawn barrel
        # --------------------------------------------------------------
        barrel_bp = bp_lib.find("static.prop.barrel")
        bx, by, bz = args.barrel_x, args.barrel_y, args.barrel_z
        barrel_tf = carla.Transform(
            carla.Location(x=bx, y=by, z=bz),
            carla.Rotation(yaw=0.0),
        )
        barrel = world.try_spawn_actor(barrel_bp, barrel_tf)
        if barrel is None:
            raise RuntimeError(
                f"Barrel spawn failed at ({bx:.1f}, {by:.1f}, {bz:.1f}). "
                "Adjust --barrel_x/y/z or check map geometry."
            )
        actors_to_destroy.append(barrel)
        world.tick()

        bloc = barrel.get_transform().location
        print(
            f"\n[BARREL] Spawned  : {barrel.type_id}"
            f"\n[BARREL] World pos: x={bloc.x:.3f}  y={bloc.y:.3f}  z={bloc.z:.3f}"
            f"\n[BARREL] GT size  : h={BARREL_H}  w={BARREL_W}  l={BARREL_L}"
        )

        # --------------------------------------------------------------
        # Spawn ego vehicle
        # --------------------------------------------------------------
        ego_bp = None
        for candidate_id in ("vehicle.lincoln.mkz2017", "vehicle.tesla.model3",
                              "vehicle.audi.a2"):
            try:
                ego_bp = bp_lib.find(candidate_id)
                break
            except Exception:
                pass
        if ego_bp is None:
            cars = [b for b in bp_lib.filter("vehicle.*")
                    if b.has_attribute("number_of_wheels")
                    and int(b.get_attribute("number_of_wheels").as_int()) == 4]
            if not cars:
                raise RuntimeError("No 4-wheel vehicle blueprint found.")
            ego_bp = cars[0]

        if ego_bp.has_attribute("role_name"):
            ego_bp.set_attribute("role_name", "ego")

        ego_init = carla.Transform(
            carla.Location(x=bloc.x - 60.0, y=bloc.y, z=EGO_SPAWN_Z),
            carla.Rotation(yaw=0.0),
        )
        ego = world.try_spawn_actor(ego_bp, ego_init)
        if ego is None:
            raise RuntimeError("Ego vehicle spawn failed.")
        actors_to_destroy.append(ego)
        # Disable physics so set_transform() holds exactly (no gravity sinking)
        ego.set_simulate_physics(False)
        world.tick()
        print(f"\n[EGO]    Spawned  : {ego.type_id}")

        # --------------------------------------------------------------
        # Attach LiDAR
        # --------------------------------------------------------------
        lidar_bp = bp_lib.find("sensor.lidar.ray_cast")
        for k, v in LIDAR_ATTRS.items():
            if lidar_bp.has_attribute(k):
                lidar_bp.set_attribute(k, v)

        lidar_rel = carla.Transform(
            carla.Location(x=0.0, y=0.0, z=LIDAR_Z_ABOVE_EGO),
            carla.Rotation(),
        )
        lidar_sensor = world.spawn_actor(lidar_bp, lidar_rel, attach_to=ego)
        actors_to_destroy.append(lidar_sensor)
        lidar_sensor.listen(lidar_q.put)
        world.tick()
        print(f"[LiDAR]  Attached : z=+{LIDAR_Z_ABOVE_EGO}m above ego root")
        print(f"[LiDAR]  Attrs    : {LIDAR_ATTRS}")

        # --------------------------------------------------------------
        # Build pose grid
        # --------------------------------------------------------------
        distances = [float(d) for d in args.distances.split(",")]
        poses = build_pose_grid(bloc.x, bloc.y, bloc.z, distances, VIEWPOINTS)

        n_total = len(poses) * args.num_frames_per_pose
        print(
            f"\n[GRID]   {len(poses)} poses × {args.num_frames_per_pose} frames"
            f" = {n_total} frames total"
        )
        print(f"[GRID]   Distances: {distances} m")
        print(f"[GRID]   Viewpts  : {[v[0] for v in VIEWPOINTS]}\n")

        # --------------------------------------------------------------
        # Collection loop
        # --------------------------------------------------------------
        saved = 0
        for pose_name, ego_tf in poses:
            # Teleport ego
            ego.set_transform(ego_tf)
            world.tick()   # physics applies the teleport

            for fi in range(args.num_frames_per_pose):
                # Fresh LiDAR tick from settled position
                drain(lidar_q)
                world.tick()

                try:
                    lidar_data = get_frame(lidar_q, timeout=8.0)
                except queue.Empty:
                    print(f"[WARN] LiDAR timeout  pose={pose_name}  f={fi}")
                    continue

                fname = f"{pose_name}_f{fi:02d}"

                # Live transforms (after teleport settled)
                ego_wtf   = ego.get_transform()
                lidar_wtf = lidar_sensor.get_transform()
                eloc = ego_wtf.location
                erot = ego_wtf.rotation
                lloc = lidar_wtf.location

                # Save .bin
                pts = np.frombuffer(lidar_data.raw_data, dtype=np.float32).reshape(-1, 4)
                bin_path = vel_dir / f"{fname}.bin"
                pts.tofile(str(bin_path))

                # Barrel bbox in LiDAR frame
                bh, bw, bl, bxl, byl, bzl, byaw = barrel_bbox_in_lidar(
                    barrel, lidar_wtf
                )

                # Save KITTI-style label  (class h w l x y z yaw_rad)
                lbl_path = label_dir / f"{fname}.txt"
                lbl_path.write_text(
                    f"Barrel {bh:.4f} {bw:.4f} {bl:.4f} "
                    f"{bxl:.4f} {byl:.4f} {bzl:.4f} {byaw:.6f}\n"
                )

                # Save pose JSON
                dist_xy = math.hypot(eloc.x - bloc.x, eloc.y - bloc.y)
                pose_dict = {
                    "frame": fname,
                    "ego_world": {
                        "x": round(eloc.x, 4), "y": round(eloc.y, 4),
                        "z": round(eloc.z, 4), "yaw_deg": round(erot.yaw, 4),
                    },
                    "lidar_world": {
                        "x": round(lloc.x, 4), "y": round(lloc.y, 4),
                        "z": round(lloc.z, 4),
                    },
                    "barrel_world": {
                        "x": round(bloc.x, 4), "y": round(bloc.y, 4),
                        "z": round(bloc.z, 4),
                        "h": BARREL_H, "w": BARREL_W, "l": BARREL_L,
                    },
                    "barrel_lidar_frame": {
                        "x": round(bxl, 4), "y": round(byl, 4),
                        "z": round(bzl, 4), "yaw_rad": round(byaw, 6),
                        "h": bh, "w": bw, "l": bl,
                    },
                    "ego_to_barrel_dist_m": round(dist_xy, 3),
                    "lidar_pts": int(pts.shape[0]),
                }
                (pose_dir / f"{fname}.json").write_text(
                    json.dumps(pose_dict, indent=2)
                )

                # Console print
                print(
                    f"  [{fname}]"
                    f"  ego=({eloc.x:7.2f},{eloc.y:7.2f},{eloc.z:5.2f})"
                    f"  yaw={erot.yaw:7.2f}°"
                    f"  dist={dist_xy:5.1f}m"
                    f"  barrel_lid=({bxl:6.2f},{byl:6.2f},{bzl:5.2f})"
                    f"  pts={pts.shape[0]:6d}"
                    f"  → {bin_path.relative_to(out)}"
                )
                saved += 1

        print(f"\n{'='*70}")
        print(f"[DONE]  Saved {saved} frames to: {out.resolve()}")
        print(f"        velodyne/  : {saved} .bin files (float32 Nx4)")
        print(f"        poses/     : {saved} .json files")
        print(f"        labels/    : {saved} .txt files (KITTI/OpenPCDet)")
        print(f"\n[BARREL WORLD]  ({bloc.x:.3f}, {bloc.y:.3f}, {bloc.z:.3f})")
        print(f"[EGO MAP]       see poses/ JSON files for each frame")
        print(f"{'='*70}\n")

    finally:
        # Restore async mode first, then destroy
        try:
            world.apply_settings(orig_settings)
        except Exception:
            pass
        if lidar_sensor is not None:
            try:
                lidar_sensor.stop()
            except Exception:
                pass
        for actor in reversed(actors_to_destroy):
            try:
                actor.destroy()
            except Exception:
                pass
        print("[CARLA] Cleanup done.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="CARLA 0.9.12 McityMap teleport + LiDAR test (terminal-only)"
    )
    parser.add_argument("--host",   default="localhost",
                        help="CARLA server host (default: localhost)")
    parser.add_argument("--port",   type=int, default=2000,
                        help="CARLA server port (default: 2000)")
    parser.add_argument("--map",    default="McityMap_Main",
                        help="CARLA world to load (default: McityMap_Main)")
    parser.add_argument("--out_dir", default="output/test_mcity_teleport",
                        help="Output root directory")
    parser.add_argument("--num_frames_per_pose", type=int, default=3,
                        help="LiDAR frames to collect at each pose (default: 3)")
    parser.add_argument("--barrel_x", type=float, default=DEFAULT_BARREL[0])
    parser.add_argument("--barrel_y", type=float, default=DEFAULT_BARREL[1])
    parser.add_argument("--barrel_z", type=float, default=DEFAULT_BARREL[2],
                        help="Barrel spawn z (default 0.5; raise if it sinks)")
    parser.add_argument("--distances", default=",".join(str(d) for d in DEFAULT_DISTANCES),
                        help="Comma-separated view distances in metres (default: 10,15,20)")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
