#!/usr/bin/env python3
"""
Print the current CARLA spectator pose repeatedly.

Use this while the rendered CARLA window is open. Fly the spectator to the
desired barrel/ego area with mouse + WASD, then copy the printed x,y,z,yaw.
"""

import argparse
import time

try:
    import carla
    CARLA_IMPORT_ERROR = None
except Exception as exc:
    carla = None
    CARLA_IMPORT_ERROR = exc


def main():
    parser = argparse.ArgumentParser(description="Print CARLA spectator pose.")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--interval", type=float, default=1.0)
    args = parser.parse_args()

    if carla is None:
        raise SystemExit(f"Could not import CARLA Python API: {CARLA_IMPORT_ERROR}")

    client = carla.Client(args.host, args.port)
    client.set_timeout(args.timeout)
    world = client.get_world()

    print("Move the spectator in CARLA. Press Ctrl+C here when done.")
    while True:
        tf = world.get_spectator().get_transform()
        loc = tf.location
        rot = tf.rotation
        print(
            "x={:.3f}, y={:.3f}, z={:.3f}, roll={:.2f}, pitch={:.2f}, yaw={:.2f} | "
            "--barrel-position {:.3f},{:.3f},{:.3f},0,0,{:.2f}".format(
                loc.x,
                loc.y,
                loc.z,
                rot.roll,
                rot.pitch,
                rot.yaw,
                loc.x,
                loc.y,
                loc.z,
                rot.yaw,
            ),
            flush=True,
        )
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
