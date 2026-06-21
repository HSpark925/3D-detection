#!/usr/bin/env python3
import argparse
import pickle
from pathlib import Path

import numpy as np


NUM_FEATURES = 4


def parse_header(path):
    header_lines = []
    with path.open('rb') as f:
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f'Missing DATA line in {path}')
            decoded = line.decode('ascii').strip()
            header_lines.append(decoded)
            if decoded.startswith('DATA '):
                data_offset = f.tell()
                break

    header = {}
    for line in header_lines:
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        header[parts[0]] = parts[1:]
    return header, data_offset


def dtype_from_pcd(header):
    fields = header['FIELDS']
    sizes = [int(x) for x in header['SIZE']]
    types = header['TYPE']
    counts = [int(x) for x in header.get('COUNT', ['1'] * len(fields))]

    dtype_fields = []
    for name, size, kind, count in zip(fields, sizes, types, counts):
        if kind == 'F' and size == 4:
            base = '<f4'
        elif kind == 'F' and size == 8:
            base = '<f8'
        elif kind == 'U' and size == 1:
            base = '<u1'
        elif kind == 'U' and size == 2:
            base = '<u2'
        elif kind == 'U' and size == 4:
            base = '<u4'
        elif kind == 'I' and size == 1:
            base = '<i1'
        elif kind == 'I' and size == 2:
            base = '<i2'
        elif kind == 'I' and size == 4:
            base = '<i4'
        else:
            raise ValueError(f'Unsupported PCD field type: {name} {kind}{size}')

        dtype_fields.append((name, base) if count == 1 else (name, base, (count,)))

    return np.dtype(dtype_fields)


def read_pcd_xyzi(path):
    header, data_offset = parse_header(path)
    if header.get('DATA') != ['binary']:
        raise ValueError(f'Only binary PCD is supported: {path}')

    dtype = dtype_from_pcd(header)
    num_points = int(header['POINTS'][0])
    with path.open('rb') as f:
        f.seek(data_offset)
        cloud = np.fromfile(f, dtype=dtype, count=num_points)

    points = np.stack(
        [
            cloud['x'].astype(np.float32),
            cloud['y'].astype(np.float32),
            cloud['z'].astype(np.float32),
            cloud['intensity'].astype(np.float32),
        ],
        axis=1,
    )
    keep = np.isfinite(points).all(axis=1)
    keep &= np.isfinite(points[:, :3]).all(axis=1)
    keep &= np.linalg.norm(points[:, :3], axis=1) > 1e-3
    return points[keep]


def write_infos(out_root, split, sample_ids):
    infos = [
        {
            'point_cloud': {
                'num_features': NUM_FEATURES,
                'lidar_idx': sample_id,
            }
        }
        for sample_id in sample_ids
    ]
    with (out_root / f'custom_infos_{split}.pkl').open('wb') as f:
        pickle.dump(infos, f, protocol=4)


def main():
    parser = argparse.ArgumentParser(description='Convert binary PCD files to OpenPCDet custom dataset format.')
    parser.add_argument('--pcd_dir', required=True, type=Path)
    parser.add_argument('--out_root', required=True, type=Path)
    parser.add_argument('--split', default='test')
    parser.add_argument('--limit', type=int, default=None)
    args = parser.parse_args()

    pcd_paths = sorted(args.pcd_dir.glob('*.pcd'))
    if args.limit is not None:
        pcd_paths = pcd_paths[:args.limit]
    if not pcd_paths:
        raise FileNotFoundError(f'No .pcd files under {args.pcd_dir}')

    velodyne_dir = args.out_root / 'velodyne'
    imagesets_dir = args.out_root / 'ImageSets'
    velodyne_dir.mkdir(parents=True, exist_ok=True)
    imagesets_dir.mkdir(parents=True, exist_ok=True)

    sample_ids = []
    for i, pcd_path in enumerate(pcd_paths, 1):
        sample_id = pcd_path.stem
        points = read_pcd_xyzi(pcd_path)
        points.astype(np.float32).tofile(velodyne_dir / f'{sample_id}.bin')
        sample_ids.append(sample_id)
        if i % 100 == 0 or i == len(pcd_paths):
            print(f'converted {i}/{len(pcd_paths)}: {sample_id} points={len(points)}')

    (imagesets_dir / f'{args.split}.txt').write_text('\n'.join(sample_ids) + '\n')
    write_infos(args.out_root, args.split, sample_ids)
    print(f'wrote dataset: {args.out_root}')
    print(f'wrote split: {imagesets_dir / (args.split + ".txt")}')
    print(f'wrote infos: {args.out_root / ("custom_infos_" + args.split + ".pkl")}')


if __name__ == '__main__':
    main()
