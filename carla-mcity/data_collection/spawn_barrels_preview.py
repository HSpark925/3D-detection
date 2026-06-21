#!/usr/bin/env python3
"""
Spawn traffic barrels from a CSV and keep them in the CARLA world for visual review.

Use generate_mcity_barrel_csv.py or a hand-edited CSV with these columns:
  x,y,z,roll,pitch,yaw
"""

import argparse
import csv
import random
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


def load_barrel_csv(path):
    transforms = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        required = {"x", "y", "z"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Barrel CSV missing columns: {sorted(missing)}")

        for row in reader:
            transforms.append(
                carla.Transform(
                    carla.Location(
                        x=float(row["x"]),
                        y=float(row["y"]),
                        z=float(row["z"]),
                    ),
                    carla.Rotation(
                        roll=float(row.get("roll") or 0.0),
                        pitch=float(row.get("pitch") or 0.0),
                        yaw=float(row.get("yaw") or 0.0),
                    ),
                )
            )
    return transforms


def expand_blueprints(bp_lib, filters):
    blueprints = {}
    for bp_filter in filters:
        for bp in bp_lib.filter(bp_filter):
            blueprints[bp.id] = bp
    return list(blueprints.values())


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


def safe_destroy(actor):
    if not is_actor_alive(actor):
        return
    try:
        actor.destroy()
    except RuntimeError:
        pass
    except Exception:
        pass


def spawn_barrels(world, bp_lib, transforms, filters, progress_interval=1000):
    barrel_bps = expand_blueprints(bp_lib, filters)
    if not barrel_bps:
        raise RuntimeError(f"No barrel blueprints matched filters: {filters}")

    spawned = []
    failed = []
    total = len(transforms)
    for idx, transform in enumerate(transforms, start=1):
        actor = world.try_spawn_actor(random.choice(barrel_bps), transform)
        if actor is None:
            failed.append(idx - 1)
        else:
            spawned.append(actor)
        if progress_interval and idx % progress_interval == 0:
            print(f"Spawn progress: {idx}/{total} attempted, {len(spawned)} spawned")
    return spawned, failed


def set_spectator(world, actor):
    if actor is None:
        return
    loc = actor.get_location()
    world.get_spectator().set_transform(
        carla.Transform(
            carla.Location(x=loc.x, y=loc.y - 18.0, z=loc.z + 14.0),
            carla.Rotation(pitch=-35.0, yaw=90.0),
        )
    )


def main():
    parser = argparse.ArgumentParser(
        description="Spawn CSV traffic barrels and keep them visible until Enter."
    )
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--map", default=None, help="Optional world to load, e.g. McityMap_Main")
    parser.add_argument("--barrel-csv", required=True)
    parser.add_argument("--barrel-filter", action="append", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--progress-interval", type=int, default=1000)
    parser.add_argument(
        "--keep-after-exit",
        action="store_true",
        help="Leave spawned barrels in the world after this script exits.",
    )
    args = parser.parse_args()

    ensure_carla_available()
    if args.seed is not None:
        random.seed(args.seed)

    csv_path = Path(args.barrel_csv)
    transforms = load_barrel_csv(csv_path)
    if not transforms:
        raise SystemExit(f"No barrel transforms found in {csv_path}")

    client = carla.Client(args.host, args.port)
    client.set_timeout(args.timeout)
    world = client.load_world(args.map) if args.map else client.get_world()
    bp_lib = world.get_blueprint_library()

    filters = args.barrel_filter or ["static.prop.barrel"]
    barrels = []
    try:
        barrels, failed = spawn_barrels(
            world,
            bp_lib,
            transforms,
            filters,
            progress_interval=args.progress_interval,
        )
        world.tick()
        set_spectator(world, barrels[0] if barrels else None)

        print(f"Current map: {world.get_map().name}")
        print(f"CSV: {csv_path}")
        print(f"Spawned barrels: {len(barrels)}/{len(transforms)}")
        if failed:
            print(f"Failed row indexes: {failed[:20]}")
            if len(failed) > 20:
                print(f"... plus {len(failed) - 20} more")
        print("Review in the CARLA window. Press Enter here to clean up and exit.")
        input()
    finally:
        if args.keep_after_exit:
            print("Leaving barrels in the world.")
        else:
            print("Cleaning up preview barrels...")
            for actor in reversed(barrels):
                safe_destroy(actor)


if __name__ == "__main__":
    main()
