import pickle
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2] / 'data' / 'custom_anchor_v2'
CLASS_NAMES = {'Car', 'Pedestrian', 'Barrel'}
ALIASES = {'TrafficBarrel': 'Barrel'}
SPLITS = ['train', 'val', 'train_20p_seed42', 'train_80p_seed42']
NUM_FEATURES = 4


def canonical_name(name):
    return ALIASES.get(name, name)


def parse_label(sample_id):
    label_file = ROOT / 'labels' / f'{sample_id}.txt'
    boxes = []
    names = []
    skipped = 0

    for line in label_file.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue

        first_name = canonical_name(parts[0])
        last_name = canonical_name(parts[-1])

        if first_name in CLASS_NAMES:
            name = first_name
            h, w, l = map(float, parts[1:4])
            x, y, z, yaw = map(float, parts[4:8])
            box = [x, y, z, l, w, h, yaw]
        else:
            name = last_name
            box = list(map(float, parts[:-1]))

        box = np.asarray(box, dtype=np.float32)
        valid = (
            name in CLASS_NAMES
            and box.shape == (7,)
            and np.isfinite(box).all()
            and (box[3:6] > 0).all()
        )
        if not valid:
            skipped += 1
            continue

        boxes.append(box)
        names.append(name)

    return np.asarray(boxes, dtype=np.float32).reshape(-1, 7), np.asarray(names), skipped


def main():
    for split in SPLITS:
        split_path = ROOT / 'ImageSets' / f'{split}.txt'
        sample_ids = [x.strip() for x in split_path.read_text().splitlines() if x.strip()]

        infos = []
        skipped_total = 0
        for sample_id in sample_ids:
            gt_boxes, gt_names, skipped = parse_label(sample_id)
            skipped_total += skipped
            infos.append({
                'point_cloud': {'num_features': NUM_FEATURES, 'lidar_idx': sample_id},
                'annos': {'name': gt_names, 'gt_boxes_lidar': gt_boxes[:, :7]},
            })

        out_path = ROOT / f'custom_infos_{split}.pkl'
        with out_path.open('wb') as f:
            pickle.dump(infos, f, protocol=4)
        print(f'{split}: wrote {len(infos)} infos, skipped_invalid={skipped_total}')


if __name__ == '__main__':
    main()
