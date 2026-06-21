#!/usr/bin/env python3
"""
Generate a CSV of traffic barrel transforms from the loaded CARLA map.

The output can be passed directly to collect_mcity_bbox_bin_20k.py:
  --barrel-csv data_collection/mcity_barrels.csv
"""

import argparse
import csv
import math
from pathlib import Path

try:
    import carla
    CARLA_IMPORT_ERROR = None
except ModuleNotFoundError as exc:
    carla = None
    CARLA_IMPORT_ERROR = exc
except ImportError as exc:
    carla = None
    CARLA_IMPORT_ERROR = exc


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


def parse_transform(value):
    parts = [float(x.strip()) for x in value.split(",")]
    if len(parts) not in (3, 6):
        raise argparse.ArgumentTypeError(
            "Expected x,y,z or x,y,z,roll,pitch,yaw"
        )
    if len(parts) == 3:
        parts.extend([0.0, 0.0, 0.0])
    return {
        "x": parts[0],
        "y": parts[1],
        "z": parts[2],
        "roll": parts[3],
        "pitch": parts[4],
        "yaw": parts[5],
        "source": "manual",
    }


def parse_wall_section(value):
    parts = [float(x.strip()) for x in value.split(",")]
    if len(parts) not in (5, 8):
        raise argparse.ArgumentTypeError(
            "Expected center_x,center_y,z,yaw,length or "
            "center_x,center_y,z,yaw,length,barrel_spacing,row_spacing,row_count"
        )
    if len(parts) == 5:
        parts.extend([0.75, 0.55, 2.0])
    row_count = int(parts[7])
    if parts[4] <= 0.0:
        raise argparse.ArgumentTypeError("Wall length must be positive")
    if parts[5] <= 0.0:
        raise argparse.ArgumentTypeError("Barrel spacing must be positive")
    if row_count <= 0:
        raise argparse.ArgumentTypeError("Row count must be positive")
    return {
        "center_x": parts[0],
        "center_y": parts[1],
        "z": parts[2],
        "yaw": parts[3],
        "length": parts[4],
        "barrel_spacing": parts[5],
        "row_spacing": parts[6],
        "row_count": row_count,
    }


def lateral_location(transform, offset):
    forward = transform.get_forward_vector()
    left = carla.Vector3D(x=-forward.y, y=forward.x, z=0.0)
    loc = transform.location
    return carla.Location(
        x=loc.x + left.x * offset,
        y=loc.y + left.y * offset,
        z=loc.z + left.z * offset,
    )


def distance_2d(a, b):
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])


def too_close(candidate, accepted, min_distance):
    return any(distance_2d(candidate, existing) < min_distance for existing in accepted)


def is_driving_lane(waypoint):
    return waypoint is not None and waypoint.lane_type == carla.LaneType.Driving


def edge_sides_for_waypoint(waypoint, outer_road_edges_only):
    sides = []
    if not outer_road_edges_only or not is_driving_lane(waypoint.get_left_lane()):
        sides.append("left")
    if not outer_road_edges_only or not is_driving_lane(waypoint.get_right_lane()):
        sides.append("right")
    return sides


def waypoint_to_rows(waypoint, edge_offset, z_lift, outer_road_edges_only=False):
    half_lane = waypoint.lane_width * 0.5
    left_offset = half_lane + edge_offset
    right_offset = -half_lane - edge_offset

    rows = []
    offsets = {"left": left_offset, "right": right_offset}
    for side in edge_sides_for_waypoint(waypoint, outer_road_edges_only):
        offset = offsets[side]
        loc = lateral_location(waypoint.transform, offset)
        rows.append(
            {
                "x": loc.x,
                "y": loc.y,
                "z": loc.z + z_lift,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": waypoint.transform.rotation.yaw,
                "source": side,
            }
        )
    return rows


def dense_edge_wall_rows(waypoint, args):
    half_lane = waypoint.lane_width * 0.5
    edge_offset = half_lane + args.edge_offset
    forward = waypoint.transform.get_forward_vector()
    left = carla.Vector3D(x=-forward.y, y=forward.x, z=0.0)

    along_count = max(1, int(math.floor(args.dense_edge_length / args.dense_edge_spacing)) + 1)
    along_start = -0.5 * args.dense_edge_spacing * (along_count - 1)

    rows = []
    for side in edge_sides_for_waypoint(waypoint, args.outer_road_edges_only):
        side_sign = 1.0 if side == "left" else -1.0
        for row_idx in range(args.dense_edge_rows):
            lateral = side_sign * (edge_offset + row_idx * args.dense_edge_row_spacing)
            stagger = 0.5 * args.dense_edge_spacing if row_idx % 2 else 0.0
            for along_idx in range(along_count):
                along = along_start + along_idx * args.dense_edge_spacing + stagger
                loc = waypoint.transform.location
                rows.append(
                    {
                        "x": loc.x + forward.x * along + left.x * lateral,
                        "y": loc.y + forward.y * along + left.y * lateral,
                        "z": loc.z + args.z_lift,
                        "roll": 0.0,
                        "pitch": 0.0,
                        "yaw": waypoint.transform.rotation.yaw,
                        "source": "edge_wall",
                    }
                )
    return rows


def wall_section_to_rows(section):
    yaw_rad = math.radians(section["yaw"])
    along_x = math.cos(yaw_rad)
    along_y = math.sin(yaw_rad)
    across_x = -along_y
    across_y = along_x
    count = max(2, int(math.floor(section["length"] / section["barrel_spacing"])) + 1)
    start = -0.5 * section["barrel_spacing"] * (count - 1)
    row_start = -0.5 * section["row_spacing"] * (section["row_count"] - 1)

    rows = []
    for row_idx in range(section["row_count"]):
        row_offset = row_start + section["row_spacing"] * row_idx
        stagger = 0.5 * section["barrel_spacing"] if row_idx % 2 else 0.0
        for barrel_idx in range(count):
            along_offset = start + section["barrel_spacing"] * barrel_idx + stagger
            rows.append(
                {
                    "x": section["center_x"] + along_x * along_offset + across_x * row_offset,
                    "y": section["center_y"] + along_y * along_offset + across_y * row_offset,
                    "z": section["z"],
                    "roll": 0.0,
                    "pitch": 0.0,
                    "yaw": section["yaw"],
                    "source": "wall",
                }
            )
    return rows


def build_rows(world, args):
    carla_map = world.get_map()
    rows = []

    for waypoint in carla_map.generate_waypoints(args.spacing):
        if waypoint.lane_type != carla.LaneType.Driving:
            continue
        if waypoint.is_junction and not args.include_junctions:
            continue

        if args.dense_edge_wall:
            rows.extend(dense_edge_wall_rows(waypoint, args))
            if args.limit and len(rows) >= args.limit:
                return rows[:args.limit]
            continue

        for row in waypoint_to_rows(
            waypoint,
            args.edge_offset,
            args.z_lift,
            outer_road_edges_only=args.outer_road_edges_only,
        ):
            if not too_close(row, rows, args.min_distance):
                rows.append(row)
                if args.limit and len(rows) >= args.limit:
                    return rows

    for transform in args.manual_position or []:
        if not too_close(transform, rows, args.min_distance):
            rows.append(transform)

    for wall_section in args.wall_section or []:
        rows.extend(wall_section_to_rows(wall_section))

    return rows


def write_csv(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["x", "y", "z", "roll", "pitch", "yaw", "source"]
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Create MCITY traffic barrel CSVs from CARLA waypoints."
    )
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--map", default=None, help="Optional world to load, e.g. McityMap_Main")
    parser.add_argument("--out", default="data_collection/mcity_barrels.csv")
    parser.add_argument("--spacing", type=float, default=8.0)
    parser.add_argument("--edge-offset", type=float, default=0.4)
    parser.add_argument("--z-lift", type=float, default=0.7)
    parser.add_argument("--min-distance", type=float, default=2.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--include-junctions", action="store_true")
    parser.add_argument(
        "--outer-road-edges-only",
        action="store_true",
        help="Skip inner lane-divider edges by requiring no adjacent driving lane on that side.",
    )
    parser.add_argument(
        "--dense-edge-wall",
        action="store_true",
        help="Generate dense outward barrel clusters from selected road edges.",
    )
    parser.add_argument("--dense-edge-length", type=float, default=1.8)
    parser.add_argument("--dense-edge-spacing", type=float, default=0.15)
    parser.add_argument("--dense-edge-rows", type=int, default=4)
    parser.add_argument("--dense-edge-row-spacing", type=float, default=0.25)
    parser.add_argument(
        "--manual-position",
        action="append",
        type=parse_transform,
        default=None,
        help="Add no-go/construction positions as x,y,z or x,y,z,roll,pitch,yaw.",
    )
    parser.add_argument(
        "--wall-section",
        action="append",
        type=parse_wall_section,
        default=None,
        help=(
            "Add a dense wall-like barrel section as center_x,center_y,z,yaw,length "
            "or center_x,center_y,z,yaw,length,barrel_spacing,row_spacing,row_count."
        ),
    )
    args = parser.parse_args()

    ensure_carla_available()

    client = carla.Client(args.host, args.port)
    client.set_timeout(args.timeout)
    world = client.load_world(args.map) if args.map else client.get_world()

    rows = build_rows(world, args)
    write_csv(args.out, rows)
    print(f"Wrote {len(rows)} barrel transforms to {args.out}")
    print(f"Current map: {world.get_map().name}")


if __name__ == "__main__":
    main()
