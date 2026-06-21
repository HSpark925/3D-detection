#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path


BARREL_NAME = 'TrafficBarrel'
BARREL_SIZE = (1.20, 0.80, 0.80)


def parse_anchor_pair(text):
    values = [float(value) for value in text.split(',')]
    if len(values) != 4:
        raise argparse.ArgumentTypeError('anchor pair must be x1,y1,x2,y2')
    return values


def lerp(a, b, t):
    return a + (b - a) * t


def build_barrel_positions(x1, y1, x2, y2, spacing):
    distance = math.hypot(x2 - x1, y2 - y1)
    if distance == 0:
        return []

    count = max(2, int(distance // spacing) + 1)
    yaw = math.atan2(y2 - y1, x2 - x1)
    points = []
    for idx in range(count):
        t = 0.0 if count == 1 else idx / (count - 1)
        points.append({
            'class_name': BARREL_NAME,
            'x': lerp(x1, x2, t),
            'y': lerp(y1, y2, t),
            'z': 0.0,
            'yaw': yaw,
            'h': BARREL_SIZE[0],
            'w': BARREL_SIZE[1],
            'l': BARREL_SIZE[2],
        })
    return points


def build_offsets(count, radius, seed_phase=0.0, cls_name='Car', z=0.0):
    points = []
    if count <= 0:
        return points

    for idx in range(count):
        angle = seed_phase + (2.0 * math.pi * idx / max(count, 1))
        points.append({
            'class_name': cls_name,
            'x': radius * math.cos(angle),
            'y': radius * math.sin(angle),
            'z': z,
            'yaw': angle,
        })
    return points


def format_custom_label(obj):
    return (
        f"{obj['class_name']} {obj['h']:.6f} {obj['w']:.6f} {obj['l']:.6f} "
        f"{obj['x']:.6f} {obj['y']:.6f} {obj['z']:.6f} {obj['yaw']:.6f}"
    )


def format_kitti_label(obj):
    return (
        f"{obj['class_name']} 0.00 0 0.00 0 0 0 0 "
        f"{obj['h']:.6f} {obj['w']:.6f} {obj['l']:.6f} "
        f"{obj['x']:.6f} {obj['y']:.6f} {obj['z']:.6f} {obj['yaw']:.6f}"
    )


def main():
    parser = argparse.ArgumentParser(description='Generate a CARLA layout plan with barrel-heavy anchor pairs.')
    parser.add_argument('--anchor-pair', action='append', type=parse_anchor_pair, required=True,
                        help='Anchor pair as x1,y1,x2,y2. Use multiple times for multiple segments.')
    parser.add_argument('--spacing', type=float, default=1.0)
    parser.add_argument('--car-count', type=int, default=10)
    parser.add_argument('--pedestrian-count', type=int, default=10)
    parser.add_argument('--barrel-radius', type=float, default=0.0,
                        help='Optional circular spread radius for car/ped placements around origin.')
    parser.add_argument('--output-format', choices=['custom', 'kitti'], default='custom')
    parser.add_argument('--output-json', type=Path, default=None)
    parser.add_argument('--output-labels', type=Path, default=None)
    args = parser.parse_args()

    objects = []
    for x1, y1, x2, y2 in args.anchor_pair:
        objects.extend(build_barrel_positions(x1, y1, x2, y2, args.spacing))

    if args.barrel_radius > 0:
        objects.extend(build_offsets(args.car_count, args.barrel_radius, seed_phase=0.0, cls_name='Car', z=0.0))
        objects.extend(build_offsets(args.pedestrian_count, args.barrel_radius, seed_phase=math.pi / 8, cls_name='Pedestrian', z=0.0))
    else:
        # Keep these counts explicit so the layout stays barrel-dominant.
        for idx in range(args.car_count):
            objects.append({
                'class_name': 'Car',
                'x': float(idx),
                'y': 0.0,
                'z': 0.0,
                'yaw': 0.0,
                'h': 1.50,
                'w': 1.80,
                'l': 4.00,
            })
        for idx in range(args.pedestrian_count):
            objects.append({
                'class_name': 'Pedestrian',
                'x': float(idx),
                'y': -2.0,
                'z': 0.0,
                'yaw': 0.0,
                'h': 1.80,
                'w': 0.60,
                'l': 0.60,
            })

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps({'objects': objects}, indent=2, sort_keys=True))

    if args.output_labels is not None:
        args.output_labels.parent.mkdir(parents=True, exist_ok=True)
        formatter = format_kitti_label if args.output_format == 'kitti' else format_custom_label
        lines = [formatter(obj) for obj in objects]
        args.output_labels.write_text('\n'.join(lines) + ('\n' if lines else ''))

    print(json.dumps({
        'num_objects': len(objects),
        'num_barrels': sum(1 for obj in objects if obj['class_name'] == BARREL_NAME),
        'num_cars': sum(1 for obj in objects if obj['class_name'] == 'Car'),
        'num_pedestrians': sum(1 for obj in objects if obj['class_name'] == 'Pedestrian'),
        'barrel_spacing': args.spacing,
        'output_format': args.output_format,
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()