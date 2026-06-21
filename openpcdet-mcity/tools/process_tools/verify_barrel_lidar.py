#!/usr/bin/env python3
"""
Spawns trafficcone01 at fixed distances and counts LiDAR points in the bbox.
Run before full collection to verify point density at 10–30m.

Usage:
    conda activate carla0912
    PYTHONPATH=.../carla-0.9.12-py3.7-linux-x86_64.egg \
    python tools/process_tools/verify_barrel_lidar.py
"""
import sys, time, math, queue
import numpy as np

CARLA_EGG = ("/users/PAS2119/integin1212/carla_mcity/CARLA_0.9.12/"
             "PythonAPI/carla/dist/carla-0.9.12-py3.7-linux-x86_64.egg")
sys.path.insert(0, CARLA_EGG)
import carla

TEST_PROPS = [
    "static.prop.trafficcone01",
    "static.prop.trashcan05",
    "static.prop.trashcan04",
    "static.prop.barrel",
]
EGO_BP      = "vehicle.lincoln.mkz_2020"
LIDAR_Z     = 2.01
BARREL_H    = 1.20
BARREL_W    = 0.80
BARREL_L    = 0.80
TEST_DISTS  = [5, 10, 15, 20, 25, 30]
FAR_THRESH  = 15
NEAR_THRESH = 30


def count_pts_in_box(pts, cx, cy, cz, l, w, h):
    mask = (
        (np.abs(pts[:, 0] - cx) < l / 2) &
        (np.abs(pts[:, 1] - cy) < w / 2) &
        (np.abs(pts[:, 2] - cz) < h / 2)
    )
    return int(mask.sum())


def main():
    client = carla.Client("localhost", 2000)
    client.set_timeout(15.0)
    world  = client.get_world()
    bp_lib = world.get_blueprint_library()

    settings = world.get_settings()
    settings.synchronous_mode    = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)

    ego_bp = bp_lib.find(EGO_BP)
    assert ego_bp, f"{EGO_BP} not found"

    lidar_bp = bp_lib.find("sensor.lidar.ray_cast")
    lidar_bp.set_attribute("channels",           "64")
    lidar_bp.set_attribute("range",              "100")
    lidar_bp.set_attribute("points_per_second",  "1200000")
    lidar_bp.set_attribute("rotation_frequency", "20")
    lidar_bp.set_attribute("sensor_tick",        "0.05")

    spawn_pts = world.get_map().get_spawn_points()
    base_tf   = spawn_pts[0]

    for prop_id in TEST_PROPS:
        barrel_bp = bp_lib.find(prop_id)
        if not barrel_bp:
            print(f"\n{prop_id}: not found, skip")
            continue

        print(f"\n{'='*56}")
        print(f"  Prop: {prop_id}")
        print(f"{'Dist':>6}  {'pts_in_box':>10}  {'threshold':>10}  {'pass':>6}")
        print(f"{'-'*44}")

        for dist in TEST_DISTS:
            ego_tf = carla.Transform(
                carla.Location(x=base_tf.location.x,
                               y=base_tf.location.y,
                               z=base_tf.location.z + 0.3),
                base_tf.rotation,
            )
            yaw_r = math.radians(base_tf.rotation.yaw)
            bx = base_tf.location.x + dist * math.cos(yaw_r)
            by = base_tf.location.y + dist * math.sin(yaw_r)

            wp = world.get_map().get_waypoint(
                carla.Location(x=bx, y=by, z=base_tf.location.z),
                project_to_road=True)
            bz = (wp.transform.location.z if wp else base_tf.location.z) + 0.01

            barrel_tf = carla.Transform(carla.Location(x=bx, y=by, z=bz))

            ego    = world.try_spawn_actor(ego_bp, ego_tf)
            barrel = world.try_spawn_actor(barrel_bp, barrel_tf)

            if not ego or not barrel:
                print(f"{dist:>5}m  spawn failed")
                for a in [ego, barrel]:
                    if a: a.destroy()
                continue

            lidar_tf = carla.Transform(carla.Location(z=LIDAR_Z))
            scan_q   = queue.Queue()
            lidar    = world.spawn_actor(lidar_bp, lidar_tf, attach_to=ego)
            lidar.listen(scan_q.put)

            for _ in range(10):
                world.tick()

            # drain queue, use LATEST scan
            raw = None
            while not scan_q.empty():
                raw = scan_q.get_nowait()

            lidar.stop(); lidar.destroy()
            barrel.destroy(); ego.destroy()
            world.tick()

            if raw is None:
                print(f"{dist:>5}m  no scan")
                continue

            pts = np.frombuffer(raw.raw_data, dtype=np.float32).reshape(-1, 4)
            cx  = float(dist)
            cy  = 0.0
            cz  = -LIDAR_Z + BARREL_H / 2.0

            # Also try a wider z search to diagnose z-offset issues
            n_tight = count_pts_in_box(pts, cx, cy, cz, BARREL_L, BARREL_W, BARREL_H)
            n_wide  = count_pts_in_box(pts, cx, cy, cz, BARREL_L+0.2, BARREL_W+0.2, BARREL_H+0.4)

            thresh = FAR_THRESH if dist >= 15 else NEAR_THRESH
            passed = "✅" if n_tight >= thresh else "❌"
            print(f"{dist:>5}m  {n_tight:>6} ({n_wide:>4} wide)  {thresh:>10}  {passed:>6}")

    settings.synchronous_mode = False
    world.apply_settings(settings)
    print("\n완료")


if __name__ == "__main__":
    main()
