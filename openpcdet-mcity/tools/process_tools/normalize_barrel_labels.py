#!/usr/bin/env python3
import argparse
from pathlib import Path


ALIASES = {
    'TrafficBarrel': 'Barrel',
}


def canonical_name(name):
    return ALIASES.get(name, name)


def format_custom_line(name, h, w, length, x, y, z, yaw):
    return f'{name} {h:.6f} {w:.6f} {length:.6f} {x:.6f} {y:.6f} {z:.6f} {yaw:.6f}'


def format_kitti_line(name, h, w, length, x, y, z, yaw):
    return (
        f'{name} 0.00 0 0.00 0 0 0 0 '
        f'{h:.6f} {w:.6f} {length:.6f} {x:.6f} {y:.6f} {z:.6f} {yaw:.6f}'
    )


def convert_line(parts, barrel_h, barrel_w, barrel_l, output_format):
    if not parts:
        return None

    raw_first_name = parts[0]
    raw_last_name = parts[-1]
    first_name = canonical_name(raw_first_name)
    last_name = canonical_name(raw_last_name)

    if first_name in {'Car', 'Pedestrian', 'Barrel'} and len(parts) >= 15:
        # KITTI-style: name trunc occ alpha bbox h w l x y z yaw.
        name = raw_first_name if output_format == 'kitti' else first_name
        h, w, length = map(float, parts[8:11])
        x, y, z, yaw = map(float, parts[11:15])
    elif first_name in {'Car', 'Pedestrian', 'Barrel'} and len(parts) >= 8:
        # CARLA/custom style: name h w l x y z yaw.
        name = raw_first_name if output_format == 'kitti' else first_name
        h, w, length = map(float, parts[1:4])
        x, y, z, yaw = map(float, parts[4:8])
    elif last_name in {'Car', 'Pedestrian', 'Barrel'} and len(parts) >= 8:
        # OpenPCDet tutorial style: x y z l w h yaw name.
        name = raw_last_name if output_format == 'kitti' else last_name
        x, y, z, length, w, h, yaw = map(float, parts[:7])
    else:
        return None

    if name == 'Barrel':
        h, w, length = barrel_h, barrel_w, barrel_l

    if output_format == 'kitti':
        return format_kitti_line(name, h, w, length, x, y, z, yaw)

    return format_custom_line(name, h, w, length, x, y, z, yaw)


def main():
    parser = argparse.ArgumentParser(description='Normalize custom labels and set traffic barrel dimensions.')
    parser.add_argument('--label_dir', type=Path, required=True)
    parser.add_argument('--out_dir', type=Path, default=None)
    parser.add_argument('--barrel_h', type=float, default=1.20)
    parser.add_argument('--barrel_w', type=float, default=0.80)
    parser.add_argument('--barrel_l', type=float, default=0.80)
    parser.add_argument('--output_format', choices=['custom', 'kitti'], default='custom')
    args = parser.parse_args()

    out_dir = args.out_dir or args.label_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    total_in = total_out = 0
    for label_path in sorted(args.label_dir.glob('*.txt')):
        converted = []
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if parts:
                total_in += 1
            out_line = convert_line(parts, args.barrel_h, args.barrel_w, args.barrel_l, args.output_format)
            if out_line is not None:
                converted.append(out_line)
                total_out += 1
        (out_dir / label_path.name).write_text('\n'.join(converted) + ('\n' if converted else ''))

    print(f'normalized labels: {out_dir}')
    print(f'objects in={total_in} out={total_out}')


if __name__ == '__main__':
    main()
