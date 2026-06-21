#!/usr/bin/env python3
"""
Generate simple traffic-barrel line CSVs from user-provided road-edge anchors.

Each anchor or anchor pair defines one road-edge line. Barrels are placed in a
single row at fixed spacing, which keeps previews and data collection compact.

Individual anchors use the provided yaw for line direction. Anchor pairs use the
segment direction and interpolate Z between the endpoints.

Example:
  python3 data_collection/generate_anchor_barrel_wall_csv.py \
    --anchor-pair "58.273,34.803,274.775,-90.78:44.533,34.990,274.775,-90.78" \
    --out data_collection/mcity_barrels.csv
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
            "Could not import CARLA Python API. Set PYTHONPATH to the CARLA 0.9.12 egg."
            f"{extra}"
        )


def parse_anchor(value):
    parts = [float(x.strip()) for x in value.split(",")]
    if len(parts) == 4:
        x, y, z, yaw = parts
    elif len(parts) == 6:
        x, y, z, _roll, _pitch, yaw = parts
    else:
        raise argparse.ArgumentTypeError(
            "Anchor must be x,y,z,yaw or x,y,z,roll,pitch,yaw"
        )
    return {"x": x, "y": y, "z": z, "yaw": yaw}


def parse_anchor_pair(value):
    pieces = value.split(":")
    if len(pieces) != 2:
        raise argparse.ArgumentTypeError(
            "Anchor pair must be start_anchor:end_anchor"
        )
    return parse_anchor(pieces[0]), parse_anchor(pieces[1])


def segment_rows(start, end, args):
    dx = end["x"] - start["x"]
    dy = end["y"] - start["y"]
    dz = end["z"] - start["z"]
    length = math.hypot(dx, dy)
    if length <= 0.0:
        return []

    ux = dx / length
    uy = dy / length
    yaw = math.degrees(math.atan2(uy, ux)) if args.align_yaw_to_segment else start["yaw"]

    if args.fill_segment:
        count = int(math.floor(length / args.spacing)) + 1
        include_endpoint = not math.isclose((count - 1) * args.spacing, length)
    else:
        count = max(1, args.count)
        include_endpoint = False
    rows = []

    for idx in range(count):
        distance = min(length, idx * args.spacing)
        t = distance / length
        rows.append(
            {
                "x": start["x"] + ux * distance,
                "y": start["y"] + uy * distance,
                "z": start["z"] + dz * t + args.z_lift,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": yaw,
                "source": "anchor_line",
            }
        )

    if include_endpoint:
        rows.append(
            {
                "x": end["x"],
                "y": end["y"],
                "z": end["z"] + args.z_lift,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": yaw,
                "source": "anchor_line",
            }
        )

    return rows


def anchor_line_rows(anchor, args):
    rad = math.radians(anchor["yaw"])
    forward_x = math.cos(rad)
    forward_y = math.sin(rad)
    count = max(1, args.count)

    return [
        {
            "x": anchor["x"] + forward_x * idx * args.spacing,
            "y": anchor["y"] + forward_y * idx * args.spacing,
            "z": anchor["z"] + args.z_lift,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": anchor["yaw"],
            "source": "anchor_line",
        }
        for idx in range(count)
    ]


def write_csv(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["x", "y", "z", "roll", "pitch", "yaw", "source"]
        )
        writer.writeheader()
        writer.writerows(rows)


def snap_rows_to_road(rows, world, z_lift):
    carla_map = world.get_map()
    snapped = 0
    for row in rows:
        waypoint = carla_map.get_waypoint(
            carla.Location(x=float(row["x"]), y=float(row["y"]), z=0.0),
            project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )
        if waypoint is None:
            continue
        row["z"] = waypoint.transform.location.z + z_lift
        snapped += 1
    return snapped


def main():
    parser = argparse.ArgumentParser(
        description="Create traffic-barrel lines from explicit road-edge anchors."
    )
    parser.add_argument("--out", default="data_collection/mcity_barrels.csv")
    parser.add_argument(
        "--anchor-pair",
        action="append",
        type=parse_anchor_pair,
        default=None,
        help=(
            "Segment as start:end, where each anchor is x,y,z,yaw or "
            "x,y,z,roll,pitch,yaw."
        ),
    )
    parser.add_argument(
        "--anchor",
        action="append",
        type=parse_anchor,
        default=None,
        help="Individual edge anchor as x,y,z,yaw or x,y,z,roll,pitch,yaw.",
    )
    parser.add_argument("--spacing", type=float, default=1.0)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument(
        "--fill-segment",
        action="store_true",
        help="For anchor pairs, place barrels from start to end using --spacing and include the endpoint.",
    )
    parser.add_argument("--rows", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--row-spacing", type=float, default=0.35, help=argparse.SUPPRESS)
    parser.add_argument("--cluster-length", type=float, default=1.8, help=argparse.SUPPRESS)
    parser.add_argument("--cluster-width", type=float, default=0.8, help=argparse.SUPPRESS)
    parser.add_argument("--z-lift", type=float, default=0.0)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--map", default=None, help="Optional world to load, e.g. McityMap_Main")
    parser.add_argument(
        "--snap-z-to-road",
        action="store_true",
        help="Ignore anchor z and set every generated barrel z from the nearest driving waypoint.",
    )
    parser.add_argument(
        "--road-z-lift",
        type=float,
        default=0.5,
        help="Height added after --snap-z-to-road.",
    )
    parser.add_argument(
        "--align-yaw-to-segment",
        action="store_true",
        help="Use the segment direction for barrel yaw instead of the first anchor yaw.",
    )
    args = parser.parse_args()

    if args.spacing <= 0.0:
        raise SystemExit("--spacing must be positive")
    if args.count <= 0:
        raise SystemExit("--count must be positive")
    if not args.anchor_pair and not args.anchor:
        raise SystemExit("Provide at least one --anchor-pair or --anchor")

    rows = []
    for anchor in args.anchor or []:
        rows.extend(anchor_line_rows(anchor, args))
    for start, end in args.anchor_pair or []:
        rows.extend(segment_rows(start, end, args))

    if args.snap_z_to_road:
        ensure_carla_available()
        client = carla.Client(args.host, args.port)
        client.set_timeout(args.timeout)
        world = client.load_world(args.map) if args.map else client.get_world()
        snapped = snap_rows_to_road(rows, world, args.road_z_lift)
        print(f"Snapped {snapped}/{len(rows)} rows to road z")

    write_csv(args.out, rows)
    print(f"Wrote {len(rows)} barrel transforms to {args.out}")


if __name__ == "__main__":
    main()
