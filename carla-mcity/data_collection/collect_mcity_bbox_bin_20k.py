#!/usr/bin/env python3
"""
CARLA 0.9.12 LiDAR + 3D bbox dataset collector.

Output:
  velodyne/000000.bin  float32 Nx4 LiDAR points
  labels/000000.txt    KITTI-like labels: class h w l x y z yaw
  metadata.json        run configuration
"""

import argparse
import csv
import json
import math
import queue
import random
from pathlib import Path

import numpy as np

try:
    import carla
    CARLA_IMPORT_ERROR = None
except ModuleNotFoundError as exc:
    carla = None
    CARLA_IMPORT_ERROR = exc
except ImportError as exc:
    carla = None
    CARLA_IMPORT_ERROR = exc


DEFAULT_LIDAR_ATTRS = {
    "channels": "64",
    "range": "50",
    "points_per_second": "1300000",
    "rotation_frequency": "20",
    "upper_fov": "10",
    "lower_fov": "-30",
}

# ---------------------------------------------------------------------------
# Barrel GT label bounding-box override
# ---------------------------------------------------------------------------
# CARLA's static.prop.barrel mesh extent does NOT match real traffic barrel
# dimensions.  We fix the GT label size here so:
#   • model learns anchor-matching for the real object size
#   • anchor config [[l=0.80, w=0.80, h=1.20]] stays consistent
#
# KITTI label order:   class  h   w   l   x  y  z  yaw
# OpenPCDet box order: x y z  dx  dy  dz  heading  class
#                              ^l  ^w  ^h
#
# So h=1.20 m (tall orange barrel), w=0.80 m, l=0.80 m (square footprint).
# Set to None to use the raw CARLA bbox extent instead.
DEFAULT_BARREL_BBOX_OVERRIDE = (1.20, 0.80, 0.80)  # (h, w, l) in metres


# ---------------------------------------------------------------------------
# Distance-adaptive LiDAR point-count thresholds
# ---------------------------------------------------------------------------
# LiDAR returns drop roughly as 1/r² so a flat threshold across all distances
# either rejects valid far objects or admits invalid near clutter.
#
# Format per class: [(max_range_m, min_pts), ...]  checked in ascending order.
# If the object is beyond the last listed range → _REJECT_THRESHOLD is used
# (set high so virtually no actor passes → behaves as a hard distance cut-off).
#
# Tuned for 64-ch Ouster-class LiDAR at ~2.2 m mount height, 100 m range:
#
#   Car (4.5 × 1.8 × 1.5 m):
#       0-25 m  → 30 pts  (full roof/bonnet visible, dense)
#      25-50 m  → 15 pts  (side profile partial, still reliable)
#      50-80 m  →  5 pts  (sparse side hits, usable training sample)
#       >80 m   → reject
#
#   Pedestrian (0.6 × 0.6 × 1.8 m):
#       0-20 m  → 15 pts  (torso/legs visible)
#      20-40 m  →  5 pts  (a few hits, still labelable)
#       >40 m   → reject
#
#   Barrel (1.20 × 0.80 × 0.80 m):
#       0-18 m  → 30 pts  (dense cylinder wall returns)
#      18-35 m  → 15 pts  (sparse but distinctive shape)
#       >35 m   → reject
#
_DISTANCE_THRESHOLDS = {
    "Car": [
        (25.0, 30),
        (50.0, 15),
        (80.0,  5),
    ],
    "Pedestrian": [
        (20.0, 15),
        (40.0,  5),
    ],
    "Barrel": [
        (18.0, 30),
        (35.0, 15),
    ],
}
# Points required when actor exceeds all listed ranges → effective distance cut-off.
_REJECT_THRESHOLD = 30


def parse_kv_csv(value):
    parsed = {}
    if not value:
        return parsed
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise argparse.ArgumentTypeError("Expected comma-separated key=value pairs")
        key, val = item.split("=", 1)
        parsed[key.strip()] = val.strip()
    return parsed


def parse_label_filters(value):
    labels = {}
    if not value:
        return labels
    for item in value.split(";"):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise argparse.ArgumentTypeError(
                "Expected LABEL=blueprint_filter[,blueprint_filter];..."
            )
        label, filters = item.split("=", 1)
        parsed_filters = [f.strip() for f in filters.split(",") if f.strip()]
        if not label.strip() or not parsed_filters:
            raise argparse.ArgumentTypeError("Each label entry needs a name and filters")
        labels[label.strip()] = parsed_filters
    return labels


def parse_min_visible_points(value):
    thresholds = {}
    if not value:
        return thresholds
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise argparse.ArgumentTypeError("Expected comma-separated CLASS:COUNT entries")
        cls, count = item.split(":", 1)
        cls = cls.strip()
        if not cls:
            raise argparse.ArgumentTypeError("Class name cannot be empty")
        thresholds[cls] = int(count)
    return thresholds


def ensure_carla_available():
    if carla is None:
        extra = ""
        if CARLA_IMPORT_ERROR is not None:
            extra = f"\nOriginal import error: {CARLA_IMPORT_ERROR}"
        raise SystemExit(
            "Could not import CARLA Python API. Set PYTHONPATH to the CARLA 0.9.12 egg, e.g.\n"
            "PYTHONPATH=/users/PAS2119/integin1212/carla_mcity/CARLA_0.9.12/"
            "PythonAPI/carla/dist/carla-0.9.12-py3.7-linux-x86_64.egg"
            f"{extra}"
        )


def mkdir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def is_actor_alive(actor):
    if actor is None:
        return False
    try:
        alive = getattr(actor, "is_alive", True)
        return alive() if callable(alive) else bool(alive)
    except RuntimeError:
        return False
    except Exception:
        return False


def safe_stop(actor):
    if not is_actor_alive(actor):
        return
    try:
        actor.stop()
    except RuntimeError:
        pass
    except Exception:
        pass


def safe_destroy(actor):
    if not is_actor_alive(actor):
        return
    try:
        actor.destroy()
    except RuntimeError:
        pass
    except Exception:
        pass


def drain_queue(sensor_queue):
    while True:
        try:
            sensor_queue.get_nowait()
        except queue.Empty:
            break


def actor_matches_filter(type_id, bp_filter):
    if bp_filter.endswith("*"):
        return type_id.startswith(bp_filter[:-1])
    return type_id == bp_filter


def expand_blueprints(bp_lib, filters):
    blueprints = {}
    for bp_filter in filters:
        for bp in bp_lib.filter(bp_filter):
            blueprints[bp.id] = bp
    return list(blueprints.values())


def choose_blueprint(bp_lib, filters, description):
    blueprints = expand_blueprints(bp_lib, filters)
    if not blueprints:
        raise RuntimeError(f"No {description} blueprint matched filters: {filters}")
    return random.choice(blueprints)


def set_recommended_attribute(bp, name):
    if not bp.has_attribute(name):
        return
    try:
        values = bp.get_attribute(name).recommended_values
        if values:
            bp.set_attribute(name, random.choice(values))
    except Exception:
        pass


def lifted_transform(transform, z_lift):
    return carla.Transform(
        carla.Location(
            x=transform.location.x,
            y=transform.location.y,
            z=transform.location.z + z_lift,
        ),
        transform.rotation,
    )


def parse_manual_transform(value):
    parts = [float(x.strip()) for x in value.split(",")]
    if len(parts) != 6:
        raise argparse.ArgumentTypeError("Manual transform must be x,y,z,roll,pitch,yaw")
    return carla.Transform(
        carla.Location(x=parts[0], y=parts[1], z=parts[2]),
        carla.Rotation(roll=parts[3], pitch=parts[4], yaw=parts[5]),
    )


def parse_barrel_position(value):
    parts = [float(x.strip()) for x in value.split(",")]
    if len(parts) not in (3, 6):
        raise argparse.ArgumentTypeError("Barrel position must be x,y,z or x,y,z,roll,pitch,yaw")
    if len(parts) == 3:
        parts.extend([0.0, 0.0, 0.0])
    return carla.Transform(
        carla.Location(x=parts[0], y=parts[1], z=parts[2]),
        carla.Rotation(roll=parts[3], pitch=parts[4], yaw=parts[5]),
    )


def road_snapped_transform(world, transform, z_lift=0.0):
    waypoint = world.get_map().get_waypoint(
        carla.Location(x=transform.location.x, y=transform.location.y, z=0.0),
        project_to_road=True,
        lane_type=carla.LaneType.Driving,
    )
    if waypoint is None:
        return transform, False
    return (
        carla.Transform(
            carla.Location(
                x=transform.location.x,
                y=transform.location.y,
                z=waypoint.transform.location.z + z_lift,
            ),
            transform.rotation,
        ),
        True,
    )


def snap_transforms_to_road(world, transforms, z_lift=0.0):
    snapped = []
    count = 0
    for transform in transforms:
        snapped_transform, did_snap = road_snapped_transform(world, transform, z_lift)
        snapped.append(snapped_transform)
        count += int(did_snap)
    return snapped, count


def load_barrel_csv(path):
    transforms = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        required = {"x", "y", "z"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Barrel CSV missing columns: {sorted(missing)}")

        for row in reader:
            roll = float(row.get("roll") or 0.0)
            pitch = float(row.get("pitch") or 0.0)
            yaw = float(row.get("yaw") or 0.0)
            transforms.append(
                carla.Transform(
                    carla.Location(x=float(row["x"]), y=float(row["y"]), z=float(row["z"])),
                    carla.Rotation(roll=roll, pitch=pitch, yaw=yaw),
                )
            )
    return transforms


def default_manual_transforms():
    return [
        carla.Transform(carla.Location(x=0.0, y=0.0, z=2.0), carla.Rotation(yaw=0.0)),
        carla.Transform(carla.Location(x=10.0, y=0.0, z=2.0), carla.Rotation(yaw=0.0)),
        carla.Transform(carla.Location(x=-10.0, y=0.0, z=2.0), carla.Rotation(yaw=180.0)),
        carla.Transform(carla.Location(x=0.0, y=10.0, z=2.0), carla.Rotation(yaw=90.0)),
        carla.Transform(carla.Location(x=0.0, y=-10.0, z=2.0), carla.Rotation(yaw=-90.0)),
    ]


def spawn_ego_vehicle(world, bp_lib, ego_filters, z_lift, manual_transforms, prefer_manual=False):
    ego_bp = choose_blueprint(bp_lib, ego_filters, "ego vehicle")
    if ego_bp.has_attribute("role_name"):
        ego_bp.set_attribute("role_name", "ego")
    set_recommended_attribute(ego_bp, "color")

    spawn_points = list(world.get_map().get_spawn_points())
    random.shuffle(spawn_points)
    print(f"Found map spawn points: {len(spawn_points)}")

    def try_manual(label):
        for idx, transform in enumerate(manual_transforms):
            ego = world.try_spawn_actor(ego_bp, transform)
            if ego is not None:
                print(f"Ego spawned at {label} {idx}: {transform.location}")
                return ego
        return None

    if prefer_manual:
        ego = try_manual("manual preferred")
        if ego is not None:
            return ego

    for idx, spawn_point in enumerate(spawn_points):
        transform = lifted_transform(spawn_point, z_lift)
        ego = world.try_spawn_actor(ego_bp, transform)
        if ego is not None:
            print(f"Ego spawned at map spawn point {idx}: {transform.location}")
            return ego

    ego = try_manual("manual fallback")
    if ego is not None:
        return ego

    raise RuntimeError("Failed to spawn ego vehicle after all spawn-point and manual retries")


def spawn_traffic_vehicles(
    world,
    bp_lib,
    count,
    filters,
    ego,
    z_lift,
    min_ego_distance,
    tm_port,
    near_location=None,
    near_radius=None,
    near_min_distance=None,
):
    vehicles = []
    vehicle_bps = expand_blueprints(bp_lib, filters)
    spawn_points = list(world.get_map().get_spawn_points())
    random.shuffle(spawn_points)

    if not vehicle_bps:
        print(f"No traffic vehicle blueprints matched {filters}; skipping vehicles")
        return vehicles
    if not spawn_points and near_location is None:
        print("No map spawn points; skipping traffic vehicles")
        return vehicles

    ego_loc = None
    if is_actor_alive(ego):
        try:
            ego_loc = ego.get_location()
        except RuntimeError:
            ego_loc = None

    def spawn_one(transform):
        bp = random.choice(vehicle_bps)
        if bp.has_attribute("role_name"):
            bp.set_attribute("role_name", "autopilot")
        set_recommended_attribute(bp, "color")

        actor = world.try_spawn_actor(bp, lifted_transform(transform, z_lift))
        if actor is None:
            return None
        try:
            actor.set_autopilot(True, tm_port)
        except RuntimeError:
            pass
        return actor

    if near_location is not None and near_radius is not None:
        attempts = 0
        max_attempts = max(count * 80, 300)
        carla_map = world.get_map()
        min_dist = min_ego_distance if near_min_distance is None else near_min_distance
        while len(vehicles) < count and attempts < max_attempts:
            attempts += 1
            distance = random.uniform(min_dist, near_radius)
            angle = random.uniform(-math.pi, math.pi)
            candidate = carla.Location(
                x=near_location.x + math.cos(angle) * distance,
                y=near_location.y + math.sin(angle) * distance,
                z=0.0,
            )
            waypoint = carla_map.get_waypoint(
                candidate,
                project_to_road=True,
                lane_type=carla.LaneType.Driving,
            )
            if waypoint is None:
                continue
            transform = waypoint.transform
            if ego_loc is not None and transform.location.distance(ego_loc) < min_dist:
                continue
            actor = spawn_one(transform)
            if actor is not None:
                vehicles.append(actor)

        if len(vehicles) >= count:
            return vehicles

    for spawn_point in spawn_points:
        if len(vehicles) >= count:
            break
        if ego_loc is not None and spawn_point.location.distance(ego_loc) < min_ego_distance:
            continue

        actor = spawn_one(spawn_point)
        if actor is not None:
            vehicles.append(actor)

    return vehicles


def spawn_pedestrians(world, bp_lib, count, filters, z_lift, walker_speed, near_location=None, near_radius=None):
    walkers = []
    controllers = []
    walker_bps = expand_blueprints(bp_lib, filters)
    if not walker_bps:
        print(f"No pedestrian blueprints matched {filters}; skipping pedestrians")
        return walkers, controllers

    attempts = 0
    max_attempts = max(count * 50, 200)
    while len(walkers) < count and attempts < max_attempts:
        attempts += 1
        loc = world.get_random_location_from_navigation()
        if loc is None:
            continue
        if near_location is not None and near_radius is not None:
            if loc.distance(near_location) > near_radius:
                continue
        loc.z += z_lift
        actor = world.try_spawn_actor(random.choice(walker_bps), carla.Transform(loc))
        if actor is not None:
            walkers.append(actor)

    try:
        controller_bp = bp_lib.find("controller.ai.walker")
    except Exception:
        print("controller.ai.walker blueprint not found; pedestrians will remain static")
        return walkers, controllers

    for walker in walkers:
        controller = world.try_spawn_actor(controller_bp, carla.Transform(), walker)
        if controller is not None:
            controllers.append(controller)

    world.tick()

    for controller in controllers:
        if not is_actor_alive(controller):
            continue
        destination = world.get_random_location_from_navigation()
        if destination is None:
            continue
        try:
            controller.start()
            controller.go_to_location(destination)
            controller.set_max_speed(walker_speed)
        except RuntimeError:
            pass

    return walkers, controllers


def spawn_barrels(
    world,
    bp_lib,
    count,
    filters,
    radius,
    z_lift,
    fixed_transforms=None,
    near_location=None,
    min_distance=5.0,
    max_distance=20.0,
):
    barrels = []
    barrel_bps = expand_blueprints(bp_lib, filters)

    if not barrel_bps:
        print(f"No barrel/prop blueprints matched {filters}; skipping barrels")
        return barrels

    fixed_transforms = fixed_transforms or []
    total_fixed = len(fixed_transforms)
    for idx, transform in enumerate(fixed_transforms, start=1):
        actor = world.try_spawn_actor(random.choice(barrel_bps), transform)
        if actor is not None:
            barrels.append(actor)
        if total_fixed > 1000 and idx % 5000 == 0:
            print(f"Barrel fixed-spawn progress: {idx}/{total_fixed} attempted, {len(barrels)} spawned")

    remaining = max(0, count - len(barrels))
    if remaining == 0:
        return barrels

    spawn_points = list(world.get_map().get_spawn_points())
    if near_location is None and not spawn_points:
        print("No map spawn points; skipping barrels")
        return barrels

    for _ in range(remaining):
        if near_location is not None:
            distance = random.uniform(min_distance, max_distance)
            angle = random.uniform(-math.pi, math.pi)
            loc = carla.Location(
                x=near_location.x + math.cos(angle) * distance,
                y=near_location.y + math.sin(angle) * distance,
                z=near_location.z + z_lift,
            )
        else:
            base = random.choice(spawn_points).location
            loc = carla.Location(
                x=base.x + random.uniform(-radius, radius),
                y=base.y + random.uniform(-radius, radius),
                z=base.z + z_lift,
            )
        transform = carla.Transform(loc, carla.Rotation(yaw=random.uniform(0.0, 360.0)))
        actor = world.try_spawn_actor(random.choice(barrel_bps), transform)
        if actor is not None:
            barrels.append(actor)

    return barrels


def carla_transform_to_matrix(transform):
    loc = transform.location
    rot = transform.rotation

    cy = math.cos(math.radians(rot.yaw))
    sy = math.sin(math.radians(rot.yaw))
    cr = math.cos(math.radians(rot.roll))
    sr = math.sin(math.radians(rot.roll))
    cp = math.cos(math.radians(rot.pitch))
    sp = math.sin(math.radians(rot.pitch))

    matrix = np.identity(4)
    matrix[0, 3] = loc.x
    matrix[1, 3] = loc.y
    matrix[2, 3] = loc.z

    matrix[0, 0] = cp * cy
    matrix[0, 1] = cy * sp * sr - sy * cr
    matrix[0, 2] = -cy * sp * cr - sy * sr
    matrix[1, 0] = sy * cp
    matrix[1, 1] = sy * sp * sr + cy * cr
    matrix[1, 2] = -sy * sp * cr + cy * sr
    matrix[2, 0] = sp
    matrix[2, 1] = -cp * sr
    matrix[2, 2] = cp * cr

    return matrix


def transform_location_0912(transform, location):
    """CARLA 0.9.12-compatible local-to-world transform for a Location."""
    transformed = carla.Location(x=location.x, y=location.y, z=location.z)
    result = transform.transform(transformed)
    return transformed if result is None else result


def world_to_sensor(location_world, sensor_transform):
    sensor_world = carla_transform_to_matrix(sensor_transform)
    world_sensor = np.linalg.inv(sensor_world)
    point = np.array([location_world.x, location_world.y, location_world.z, 1.0])
    return world_sensor @ point


def normalize_angle(angle_radians):
    return math.atan2(math.sin(angle_radians), math.cos(angle_radians))


def points_in_box_count(points, box):
    x, y, z, length, width, height, yaw = box
    radius_xy = math.sqrt((length / 2.0) ** 2 + (width / 2.0) ** 2)
    xyz = points[:, :3]
    near = (
        (np.abs(xyz[:, 0] - x) <= radius_xy)
        & (np.abs(xyz[:, 1] - y) <= radius_xy)
        & (np.abs(xyz[:, 2] - z) <= height / 2.0)
    )
    if not near.any():
        return 0

    rel = xyz[near] - np.array([x, y, z], dtype=np.float32)
    c = math.cos(-yaw)
    s = math.sin(-yaw)
    local_x = rel[:, 0] * c - rel[:, 1] * s
    local_y = rel[:, 0] * s + rel[:, 1] * c
    local_z = rel[:, 2]
    mask = (
        (np.abs(local_x) <= length / 2.0)
        & (np.abs(local_y) <= width / 2.0)
        & (np.abs(local_z) <= height / 2.0)
    )
    return int(mask.sum())


def actor_label(actor, label_filters):
    type_id = actor.type_id
    for label, filters in label_filters.items():
        for bp_filter in filters:
            if actor_matches_filter(type_id, bp_filter):
                return label
    return None


def target_actors(world, label_filters):
    actors = world.get_actors()
    targets = {}
    for filters in label_filters.values():
        for bp_filter in filters:
            for actor in actors.filter(bp_filter):
                targets[actor.id] = actor
    return list(targets.values())


def apply_barrel_bbox_override(label, h, w, l, override):
    """Override GT bbox dimensions for the Barrel class.

    The z-centre is shifted up by half the height difference so the **bottom**
    of the box stays at the same world z-level as the original CARLA bbox.

    Args:
        label:    class label string (e.g. "Barrel", "Car")
        h, w, l:  height / width / length from CARLA actor.bounding_box.extent
        override: (new_h, new_w, new_l) tuple or None to skip

    Returns:
        (new_h, new_w, new_l, dz)  — updated dimensions + z-centre offset
    """
    if override is None or label != "Barrel":
        return h, w, l, 0.0
    new_h, new_w, new_l = override
    # Shift centre upward so the box bottom does not float below ground.
    dz = (new_h - h) / 2.0
    return new_h, new_w, new_l, dz


def bbox_in_lidar_frame(actor, lidar_transform):
    bbox = actor.bounding_box
    actor_tf = actor.get_transform()

    center_world = transform_location_0912(actor_tf, bbox.location)
    center_lidar = world_to_sensor(center_world, lidar_transform)

    extent = bbox.extent
    height = extent.z * 2.0
    width = extent.y * 2.0
    length = extent.x * 2.0

    yaw_lidar = normalize_angle(math.radians(actor_tf.rotation.yaw - lidar_transform.rotation.yaw))

    return (
        height,
        width,
        length,
        center_lidar[0],
        center_lidar[1],
        center_lidar[2],
        yaw_lidar,
    )


def lidar_points(lidar_data):
    points = np.frombuffer(lidar_data.raw_data, dtype=np.float32).reshape((-1, 4))
    return points


def save_lidar_bin(lidar_data, path):
    points = lidar_points(lidar_data)
    points.tofile(str(path))


def collect_labels_from_actor_groups(
    actor_groups, lidar_transform, max_distance, barrel_bbox_override=DEFAULT_BARREL_BBOX_OVERRIDE, debug=False
):
    """Collect GT labels for all actor groups.

    Args:
        actor_groups:          list of (label_str, [actors]) pairs
        lidar_transform:       CARLA Transform of the LiDAR sensor in world frame
        max_distance:          discard actors further than this (metres)
        barrel_bbox_override:  (h, w, l) tuple to use for Barrel labels instead of
                               the raw CARLA bbox extent, or None to keep raw dims.
                               Defaults to DEFAULT_BARREL_BBOX_OVERRIDE.
        debug:                 if True, also return per-label stats dict
    """
    labels = []
    debug_stats = {}

    for label, actors in actor_groups:
        stats = {
            "total": len(actors),
            "dead": 0,
            "loc_fail": 0,
            "too_far": 0,
            "bbox_fail": 0,
            "kept": 0,
            "min_dist": None,
            "max_dist": None,
        }
        for actor in actors:
            if not is_actor_alive(actor):
                stats["dead"] += 1
                continue

            try:
                distance = actor.get_location().distance(lidar_transform.location)
            except RuntimeError:
                stats["loc_fail"] += 1
                continue

            stats["min_dist"] = distance if stats["min_dist"] is None else min(stats["min_dist"], distance)
            stats["max_dist"] = distance if stats["max_dist"] is None else max(stats["max_dist"], distance)

            if distance > max_distance:
                stats["too_far"] += 1
                continue

            try:
                h, w, l, x, y, z, yaw = bbox_in_lidar_frame(actor, lidar_transform)
            except (AttributeError, RuntimeError, ValueError, np.linalg.LinAlgError):
                stats["bbox_fail"] += 1
                continue

            # Apply per-class bbox dimension override (e.g. Barrel → 1.20×0.80×0.80).
            h, w, l, dz = apply_barrel_bbox_override(label, h, w, l, barrel_bbox_override)
            z += dz

            stats["kept"] += 1
            labels.append((label, h, w, l, x, y, z, yaw))

        if debug:
            debug_stats[label] = stats

    return (labels, debug_stats) if debug else labels


def collect_labels(
    world, lidar_transform, label_filters, ego_id, max_distance,
    barrel_bbox_override=DEFAULT_BARREL_BBOX_OVERRIDE,
):
    """Collect GT labels directly from the world (alternative path, not used in main).

    barrel_bbox_override: same semantics as in collect_labels_from_actor_groups.
    """
    labels = []

    for actor in target_actors(world, label_filters):
        if not is_actor_alive(actor):
            continue
        if ego_id is not None and actor.id == ego_id:
            continue

        label = actor_label(actor, label_filters)
        if label is None:
            continue

        try:
            distance = actor.get_location().distance(lidar_transform.location)
        except RuntimeError:
            continue
        if distance > max_distance:
            continue

        try:
            h, w, l, x, y, z, yaw = bbox_in_lidar_frame(actor, lidar_transform)
        except (AttributeError, RuntimeError, ValueError, np.linalg.LinAlgError):
            continue

        # Apply per-class bbox dimension override.
        h, w, l, dz = apply_barrel_bbox_override(label, h, w, l, barrel_bbox_override)
        z += dz

        labels.append((label, h, w, l, x, y, z, yaw))

    return labels


def label_counts(labels):
    counts = {}
    for label, *_ in labels:
        counts[label] = counts.get(label, 0) + 1
    return counts


def label_point_count_summary(labels, points):
    summary = {}
    for label, h, w, l, x, y, z, yaw in labels:
        count = points_in_box_count(points, (x, y, z, l, w, h, yaw))
        stats = summary.setdefault(label, {"n": 0, "min": None, "max": None, "sum": 0})
        stats["n"] += 1
        stats["sum"] += count
        stats["min"] = count if stats["min"] is None else min(stats["min"], count)
        stats["max"] = count if stats["max"] is None else max(stats["max"], count)
    for stats in summary.values():
        stats["mean"] = round(stats["sum"] / stats["n"], 2) if stats["n"] else 0.0
        del stats["sum"]
    return summary


def visible_point_threshold(label, x, y, z, min_visible_points):
    """Return the minimum LiDAR point count needed to keep a GT box as valid.

    Uses _DISTANCE_THRESHOLDS for distance-adaptive cut-offs on every class.
    Objects beyond the last listed range receive _REJECT_THRESHOLD (hard reject).
    Unknown labels fall back to the CLI-supplied min_visible_points dict.

    x, y are in the LiDAR sensor frame; math.hypot(x, y) is the XY ground
    distance from the sensor to the object centre.

    Summary (see _DISTANCE_THRESHOLDS for full table):
        Car        : 30 (0-25 m) → 15 (25-50 m) → 5 (50-80 m) → reject >80 m
        Pedestrian : 15 (0-20 m) →  5 (20-40 m)              → reject >40 m
        Barrel     : 30 (0-18 m) → 15 (18-35 m)              → reject >35 m
    """
    ranges = _DISTANCE_THRESHOLDS.get(label)
    if ranges is None:
        # Unknown label: use the flat CLI-supplied value.
        return min_visible_points.get(label, 1)

    distance_xy = math.hypot(x, y)
    for max_range, min_pts in ranges:
        if distance_xy <= max_range:
            return min_pts
    return _REJECT_THRESHOLD   # beyond all listed ranges → hard reject


def filter_visible_labels(labels, points, min_visible_points):
    if not min_visible_points:
        return labels

    visible = []
    for label, h, w, l, x, y, z, yaw in labels:
        count = points_in_box_count(points, (x, y, z, l, w, h, yaw))
        threshold = visible_point_threshold(label, x, y, z, min_visible_points)
        if count >= threshold:
            visible.append((label, h, w, l, x, y, z, yaw))
    return visible


def write_labels(path, labels):
    lines = [
        f"{label} {h:.4f} {w:.4f} {l:.4f} {x:.4f} {y:.4f} {z:.4f} {yaw:.6f}"
        for label, h, w, l, x, y, z, yaw in labels
    ]

    with open(path, "w") as f:
        f.write("\n".join(lines))


def get_sensor_data_for_frame(sensor_queue, frame, timeout):
    deadline_misses = 0
    while True:
        data = sensor_queue.get(timeout=timeout)
        if data.frame < frame:
            continue
        if data.frame == frame:
            return data
        deadline_misses += 1
        if deadline_misses > 10:
            raise RuntimeError(f"Sensor skipped target frame {frame}; got {data.frame}")


def configure_lidar(bp_lib, lidar_attrs):
    lidar_bp = bp_lib.find("sensor.lidar.ray_cast")
    for key, val in lidar_attrs.items():
        if lidar_bp.has_attribute(key):
            lidar_bp.set_attribute(key, str(val))
        else:
            print(f"LiDAR blueprint has no attribute '{key}'; ignoring it")
    return lidar_bp


def save_metadata(path, args, label_filters, lidar_attrs):
    metadata = {
        "carla_version": "0.9.12",
        "host": args.host,
        "port": args.port,
        "map": args.map,
        "frames": args.frames,
        "fixed_delta_seconds": args.fixed_delta_seconds,
        "no_rendering": args.no_rendering,
        "max_distance": args.max_distance,
        "min_visible_points": args.min_visible_points,
        "drop_empty_visible": args.drop_empty_visible,
        "max_collect_attempts": args.max_collect_attempts,
        "require_barrel": args.require_barrel,
        "min_valid_barrels": args.min_valid_barrels,
        "preferred_valid_barrels": args.preferred_valid_barrels,
        "label_filters": label_filters,
        "lidar_attrs": lidar_attrs,
        "lidar_transform": {
            "x": args.lidar_x,
            "y": args.lidar_y,
            "z": args.lidar_z,
            "roll": args.lidar_roll,
            "pitch": args.lidar_pitch,
            "yaw": args.lidar_yaw,
        },
        "actors": {
            "ego_filters": args.ego_filter,
            "vehicle_filters": args.vehicle_filter,
            "pedestrian_filters": args.pedestrian_filter,
            "barrel_filters": args.barrel_filter,
            "barrel_positions": [
                {
                    "x": t.location.x,
                    "y": t.location.y,
                    "z": t.location.z,
                    "roll": t.rotation.roll,
                    "pitch": t.rotation.pitch,
                    "yaw": t.rotation.yaw,
                }
                for t in args.barrel_position
            ],
            "vehicles": args.vehicles,
            "pedestrians": args.pedestrians,
            "barrels": args.barrels,
        },
    }
    with open(path, "w") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Stable CARLA 0.9.12 LiDAR + KITTI-like 3D bbox collector."
    )
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--map", default=None, help="Optional world to load, e.g. McityMap_Main")
    parser.add_argument("--out", default="dataset")
    parser.add_argument("--frames", type=int, default=20000)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--fixed-delta-seconds", type=float, default=0.05)
    parser.add_argument("--no-rendering", action="store_true")
    parser.add_argument("--warmup-ticks", type=int, default=10)
    parser.add_argument("--sensor-timeout", type=float, default=10.0)
    parser.add_argument("--progress-interval", type=int, default=100)

    parser.add_argument("--vehicles", "--cars", dest="vehicles", type=int, default=10)
    parser.add_argument("--pedestrians", type=int, default=10)
    parser.add_argument("--barrels", "--props", dest="barrels", type=int, default=240)
    parser.add_argument("--max-distance", type=float, default=80.0)
    parser.add_argument("--min-visible-points", type=parse_min_visible_points, default=None)
    parser.add_argument("--drop-empty-visible", action="store_true")
    parser.add_argument(
        "--max-collect-attempts",
        type=int,
        default=0,
        help="Maximum world ticks to try before stopping; 0 means unlimited.",
    )

    parser.add_argument("--traffic-manager-port", type=int, default=8000)
    parser.add_argument("--ego-filter", action="append", default=None)
    parser.add_argument("--vehicle-filter", action="append", default=None)
    parser.add_argument("--pedestrian-filter", action="append", default=None)
    parser.add_argument("--barrel-filter", action="append", default=None)
    parser.add_argument("--label-filters", type=parse_label_filters, default=None)

    parser.add_argument("--ego-z-lift", type=float, default=0.5)
    parser.add_argument("--vehicle-z-lift", type=float, default=0.3)
    parser.add_argument("--walker-z-lift", type=float, default=0.5)
    parser.add_argument("--barrel-z-lift", type=float, default=0.7)
    parser.add_argument("--barrel-radius", type=float, default=5.0)
    parser.add_argument("--barrel-near-ego", action="store_true", help="Spawn random barrels 5-20m from the ego vehicle.")
    parser.add_argument("--barrel-min-distance", type=float, default=0.0)
    parser.add_argument("--barrel-max-distance", type=float, default=40.0)
    parser.add_argument("--require-barrel", dest="require_barrel", action="store_true", default=True)
    parser.add_argument("--allow-no-barrel", dest="require_barrel", action="store_false")
    parser.add_argument("--min-valid-barrels", type=int, default=1)
    parser.add_argument("--preferred-valid-barrels", type=int, default=3)
    parser.add_argument("--barrel-position", action="append", default=None)
    parser.add_argument("--barrel-csv", default=None)
    parser.add_argument("--snap-barrel-z-to-road", dest="snap_barrel_z_to_road", action="store_true", default=True)
    parser.add_argument("--use-barrel-input-z", dest="snap_barrel_z_to_road", action="store_false")
    parser.add_argument("--barrel-road-z-lift", type=float, default=0.5)
    parser.add_argument("--min-ego-distance", type=float, default=8.0)
    parser.add_argument("--vehicle-near-ego-radius", type=float, default=None)
    parser.add_argument("--vehicle-near-ego-min-distance", type=float, default=10.0)
    parser.add_argument("--static-ego", action="store_true", help="Keep ego vehicle stationary instead of enabling autopilot.")
    parser.add_argument("--pedestrian-near-ego-radius", type=float, default=None)
    parser.add_argument("--walker-speed", type=float, default=1.4)
    parser.add_argument("--manual-ego-transform", action="append", default=None)
    parser.add_argument("--prefer-manual-ego-transform", action="store_true")
    parser.add_argument("--snap-manual-ego-z-to-road", dest="snap_manual_ego_z_to_road", action="store_true", default=True)
    parser.add_argument("--use-manual-ego-input-z", dest="snap_manual_ego_z_to_road", action="store_false")
    parser.add_argument("--manual-ego-road-z-lift", type=float, default=0.5)

    parser.add_argument("--lidar-attrs", type=parse_kv_csv, default=None)
    parser.add_argument("--lidar-x", type=float, default=0.0)
    parser.add_argument("--lidar-y", type=float, default=0.0)
    parser.add_argument("--lidar-z", type=float, default=2.2)
    parser.add_argument("--lidar-roll", type=float, default=0.0)
    parser.add_argument("--lidar-pitch", type=float, default=0.0)
    parser.add_argument("--lidar-yaw", type=float, default=0.0)

    # ------------------------------------------------------------------
    # Barrel GT bbox override
    # ------------------------------------------------------------------
    parser.add_argument(
        "--barrel-bbox",
        default="{:.2f},{:.2f},{:.2f}".format(*DEFAULT_BARREL_BBOX_OVERRIDE),
        metavar="H,W,L",
        help=(
            "Override GT bounding-box dimensions (height,width,length in metres) "
            "for the Barrel label.  This replaces the raw CARLA actor bbox extent so "
            "that training labels match the real traffic barrel size.  "
            "Default: %(default)s.  Pass 'none' to use raw CARLA bbox extent."
        ),
    )

    return parser


def parse_barrel_bbox_arg(value):
    """Parse --barrel-bbox H,W,L or 'none'.  Returns (h, w, l) tuple or None."""
    if value.lower() == "none":
        return None
    parts = value.split(",")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            f"--barrel-bbox must be H,W,L (e.g. 1.20,0.80,0.80) or 'none', got: {value!r}"
        )
    try:
        h, w, l = float(parts[0]), float(parts[1]), float(parts[2])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc))
    if h <= 0 or w <= 0 or l <= 0:
        raise argparse.ArgumentTypeError("Barrel bbox dimensions must be positive")
    return (h, w, l)


def finalize_args(args):
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)

    args.ego_filter = args.ego_filter or ["vehicle.tesla.model3", "vehicle.*"]
    args.vehicle_filter = args.vehicle_filter or ["vehicle.*"]
    args.pedestrian_filter = args.pedestrian_filter or ["walker.pedestrian.*"]
    args.barrel_filter = args.barrel_filter or ["static.prop.barrel"]

    if args.label_filters is None:
        args.label_filters = {
            "Car": args.vehicle_filter,
            "Pedestrian": args.pedestrian_filter,
            "Barrel": args.barrel_filter,
        }

    if args.min_visible_points is None:
        # These values are the fallback for labels NOT listed in _DISTANCE_THRESHOLDS.
        # Car / Pedestrian / Barrel are all handled by _DISTANCE_THRESHOLDS, so the
        # values here only matter for custom extra classes added via --label-filters.
        args.min_visible_points = {"Car": 30, "Pedestrian": 15, "Barrel": 30}

    lidar_attrs = dict(DEFAULT_LIDAR_ATTRS)
    if args.lidar_attrs:
        lidar_attrs.update(args.lidar_attrs)
    args.lidar_attrs = lidar_attrs

    if args.manual_ego_transform:
        args.manual_ego_transform = [parse_manual_transform(v) for v in args.manual_ego_transform]
    else:
        args.manual_ego_transform = default_manual_transforms()

    barrel_positions = []
    if args.barrel_position:
        barrel_positions.extend(parse_barrel_position(v) for v in args.barrel_position)
    if args.barrel_csv:
        barrel_positions.extend(load_barrel_csv(args.barrel_csv))
    args.barrel_position = barrel_positions

    # Parse barrel bbox override (str → tuple or None)
    args.barrel_bbox_override = parse_barrel_bbox_arg(args.barrel_bbox)

    # ---- startup summary ----
    print("=" * 65)
    print("Visibility thresholds (min LiDAR pts inside GT box, distance-adaptive):")
    for cls, ranges in _DISTANCE_THRESHOLDS.items():
        parts = [f"{pts} pts (0-{r} m)" if i == 0 else
                 f"{pts} pts ({_DISTANCE_THRESHOLDS[cls][i-1][0]:.0f}-{r:.0f} m)"
                 for i, (r, pts) in enumerate(ranges)]
        reject_start = ranges[-1][0]
        parts.append(f"reject >{reject_start:.0f} m")
        print(f"  {cls:<12}: " + "  |  ".join(parts))
    print(f"  Max actor distance: {args.max_distance} m  (hard cut-off before threshold check)")
    if args.barrel_bbox_override is not None:
        h, w, l = args.barrel_bbox_override
        print(
            f"Barrel GT bbox OVERRIDE: h={h:.3f} m  w={w:.3f} m  l={l:.3f} m  "
            f"→ OpenPCDet dx={l:.3f} dy={w:.3f} dz={h:.3f}"
        )
        print("  Anchor recommendation:  anchor_sizes: [[0.80, 0.80, 1.20]]  (dx, dy, dz)")
    else:
        print("Barrel GT bbox override DISABLED — using raw CARLA actor.bounding_box.extent")
    print("=" * 65)

    return args


def main():
    args = build_arg_parser().parse_args()
    ensure_carla_available()
    args = finalize_args(args)

    output_dir = Path(args.out)
    velodyne_dir = output_dir / "velodyne"
    label_dir = output_dir / "labels"
    mkdir(velodyne_dir)
    mkdir(label_dir)

    client = carla.Client(args.host, args.port)
    client.set_timeout(args.timeout)

    world = client.load_world(args.map) if args.map else client.get_world()
    print("Current map:", world.get_map().name)

    traffic_manager = client.get_trafficmanager(args.traffic_manager_port)
    traffic_manager.set_synchronous_mode(True)
    if args.seed is not None:
        traffic_manager.set_random_device_seed(args.seed)

    original_settings = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = args.fixed_delta_seconds
    settings.no_rendering_mode = args.no_rendering
    world.apply_settings(settings)

    bp_lib = world.get_blueprint_library()

    if args.snap_barrel_z_to_road and args.barrel_position:
        args.barrel_position, snapped_count = snap_transforms_to_road(
            world, args.barrel_position, args.barrel_road_z_lift
        )
        print(f"Snapped barrel transforms to road z: {snapped_count}/{len(args.barrel_position)}")

    if args.snap_manual_ego_z_to_road and args.manual_ego_transform:
        args.manual_ego_transform, snapped_count = snap_transforms_to_road(
            world, args.manual_ego_transform, args.manual_ego_road_z_lift
        )
        print(f"Snapped manual ego transforms to road z: {snapped_count}/{len(args.manual_ego_transform)}")

    save_metadata(output_dir / "metadata.json", args, args.label_filters, args.lidar_attrs)

    actors = []
    sensors = []
    walker_controllers = []
    lidar_queue = queue.Queue()
    lidar = None

    try:
        ego = spawn_ego_vehicle(
            world,
            bp_lib,
            args.ego_filter,
            args.ego_z_lift,
            args.manual_ego_transform,
            prefer_manual=args.prefer_manual_ego_transform,
        )
        actors.append(ego)
        if args.static_ego:
            try:
                ego.set_autopilot(False, args.traffic_manager_port)
                ego.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True))
            except RuntimeError:
                pass
        else:
            try:
                ego.set_autopilot(True, args.traffic_manager_port)
            except RuntimeError:
                pass

        world.tick()

        vehicles = spawn_traffic_vehicles(
            world,
            bp_lib,
            args.vehicles,
            args.vehicle_filter,
            ego,
            args.vehicle_z_lift,
            args.min_ego_distance,
            args.traffic_manager_port,
            near_location=ego.get_location() if args.vehicle_near_ego_radius is not None else None,
            near_radius=args.vehicle_near_ego_radius,
            near_min_distance=args.vehicle_near_ego_min_distance,
        )
        walkers, controllers = spawn_pedestrians(
            world,
            bp_lib,
            args.pedestrians,
            args.pedestrian_filter,
            args.walker_z_lift,
            args.walker_speed,
            near_location=ego.get_location() if args.pedestrian_near_ego_radius is not None else None,
            near_radius=args.pedestrian_near_ego_radius,
        )
        barrels = spawn_barrels(
            world,
            bp_lib,
            args.barrels,
            args.barrel_filter,
            args.barrel_radius,
            args.barrel_z_lift,
            fixed_transforms=args.barrel_position,
            near_location=ego.get_location() if args.barrel_near_ego else None,
            min_distance=args.barrel_min_distance,
            max_distance=args.barrel_max_distance,
        )
        actors.extend(vehicles)
        actors.extend(walkers)
        actors.extend(barrels)
        walker_controllers.extend(controllers)

        actor_groups = [("Car", vehicles), ("Pedestrian", walkers), ("Barrel", barrels)]

        print(f"Spawned ego: 1")
        print(f"Spawned traffic vehicles: {len(vehicles)}")
        print(f"Spawned pedestrians: {len(walkers)}")
        print(f"Spawned barrels: {len(barrels)}")
        for label, group in actor_groups:
            type_counts = {}
            for actor in group:
                type_counts[actor.type_id] = type_counts.get(actor.type_id, 0) + 1
            print(f"Spawned {label} type_ids: {type_counts}")

        lidar_bp = configure_lidar(bp_lib, args.lidar_attrs)
        lidar_tf = carla.Transform(
            carla.Location(x=args.lidar_x, y=args.lidar_y, z=args.lidar_z),
            carla.Rotation(roll=args.lidar_roll, pitch=args.lidar_pitch, yaw=args.lidar_yaw),
        )
        lidar = world.try_spawn_actor(lidar_bp, lidar_tf, attach_to=ego)
        if lidar is None:
            raise RuntimeError("Failed to spawn LiDAR sensor")
        sensors.append(lidar)
        lidar.listen(lambda data: lidar_queue.put(data))

        for _ in range(args.warmup_ticks):
            world.tick()
            drain_queue(lidar_queue)

        print("Start collecting...")
        saved = 0
        attempts = 0
        dropped_empty = 0
        dropped_no_barrel = 0

        while saved < args.frames:
            attempts += 1
            if args.max_collect_attempts and attempts > args.max_collect_attempts:
                print(
                    f"Reached max collect attempts ({args.max_collect_attempts}); "
                    f"saved {saved}/{args.frames}, dropped_empty={dropped_empty}"
                )
                break

            frame = world.tick()
            try:
                lidar_data = get_sensor_data_for_frame(
                    lidar_queue, frame, args.sensor_timeout
                )
            except queue.Empty:
                print(f"No LiDAR data for frame {frame}; skipping")
                continue
            except RuntimeError as exc:
                print(f"{exc}; skipping")
                drain_queue(lidar_queue)
                continue

            frame_id = f"{args.start_index + saved:06d}"
            try:
                lidar_transform = lidar.get_transform()
            except RuntimeError:
                print(f"LiDAR transform unavailable for frame {frame}; skipping")
                continue

            points = lidar_points(lidar_data)
            debug_frame = bool(args.progress_interval and attempts % args.progress_interval == 0)
            if debug_frame:
                raw_labels, actor_debug = collect_labels_from_actor_groups(
                    actor_groups,
                    lidar_transform,
                    args.max_distance,
                    barrel_bbox_override=args.barrel_bbox_override,
                    debug=True,
                )
            else:
                raw_labels = collect_labels_from_actor_groups(
                    actor_groups,
                    lidar_transform,
                    args.max_distance,
                    barrel_bbox_override=args.barrel_bbox_override,
                )
                actor_debug = None
            labels = filter_visible_labels(raw_labels, points, args.min_visible_points)
            if debug_frame:
                print(
                    f"Frame debug attempts={attempts}: raw={label_counts(raw_labels)} "
                    f"visible={label_counts(labels)} point_counts={label_point_count_summary(raw_labels, points)} "
                    f"points={points.shape[0]} actors={actor_debug}"
                )
            if args.drop_empty_visible and not labels:
                dropped_empty += 1
                if args.progress_interval and dropped_empty % args.progress_interval == 0:
                    print(
                        f"Dropped {dropped_empty} empty-visible frames "
                        f"(saved {saved}/{args.frames}, attempts {attempts})"
                    )
                continue

            valid_barrels = sum(1 for label, *_ in labels if label == "Barrel")
            if args.require_barrel and valid_barrels < args.min_valid_barrels:
                dropped_no_barrel += 1
                if args.progress_interval and dropped_no_barrel % args.progress_interval == 0:
                    print(
                        f"Dropped {dropped_no_barrel} frames with fewer than "
                        f"{args.min_valid_barrels} valid Barrel labels "
                        f"(saved {saved}/{args.frames}, attempts {attempts})"
                    )
                continue

            save_lidar_bin(lidar_data, velodyne_dir / f"{frame_id}.bin")
            write_labels(label_dir / f"{frame_id}.txt", labels)

            saved += 1
            if args.progress_interval and saved % args.progress_interval == 0:
                print(f"Saved {saved}/{args.frames} valid frames after {attempts} attempts")

        print("Done.")

    finally:
        print("Cleaning up...")

        for sensor in reversed(sensors):
            safe_stop(sensor)
        drain_queue(lidar_queue)
        for sensor in reversed(sensors):
            safe_destroy(sensor)

        for controller in reversed(walker_controllers):
            safe_stop(controller)
        for controller in reversed(walker_controllers):
            safe_destroy(controller)

        for actor in reversed(actors):
            safe_destroy(actor)

        try:
            world.apply_settings(original_settings)
        except Exception:
            pass
        try:
            traffic_manager.set_synchronous_mode(False)
        except Exception:
            pass


if __name__ == "__main__":
    main()
