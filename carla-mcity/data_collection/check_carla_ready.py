#!/usr/bin/env python3
"""Check that a CARLA server is accepting Python API RPCs."""

import argparse
import sys
import time

try:
    import carla
except Exception as exc:  # pragma: no cover - depends on external CARLA egg
    carla = None
    CARLA_IMPORT_ERROR = exc
else:
    CARLA_IMPORT_ERROR = None


def main():
    parser = argparse.ArgumentParser(description="Wait for CARLA to accept RPCs.")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--wait-seconds", type=float, default=120.0)
    parser.add_argument("--map", default=None, help="Optional map name to verify.")
    args = parser.parse_args()

    if carla is None:
        raise SystemExit(f"Could not import CARLA Python API: {CARLA_IMPORT_ERROR}")

    deadline = time.monotonic() + args.wait_seconds
    last_error = None
    while time.monotonic() < deadline:
        try:
            client = carla.Client(args.host, args.port)
            client.set_timeout(args.timeout)
            version = client.get_server_version()
            if args.map:
                maps = client.get_available_maps()
                map_names = {m.rsplit("/", 1)[-1] for m in maps}
                if args.map not in map_names:
                    print(
                        f"Connected to CARLA {version}, but map '{args.map}' was not listed.",
                        file=sys.stderr,
                    )
                    print("Available maps:", ", ".join(sorted(map_names)), file=sys.stderr)
                    return 2
            print(f"CARLA server is ready at {args.host}:{args.port} (version {version}).")
            return 0
        except RuntimeError as exc:
            last_error = exc
            time.sleep(2.0)

    print(
        f"Timed out after {args.wait_seconds:.0f}s waiting for CARLA at "
        f"{args.host}:{args.port}.",
        file=sys.stderr,
    )
    if last_error is not None:
        print(f"Last CARLA error: {last_error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
