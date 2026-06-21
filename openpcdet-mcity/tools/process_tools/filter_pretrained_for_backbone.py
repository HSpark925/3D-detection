"""
Strip dense-head weights from a pretrained checkpoint so that only
backbone weights (VFE, MAP_TO_BEV, BACKBONE_2D) are loaded.

The stripped checkpoint is passed via --pretrained_model to train.py.
OpenPCDet's load_params_from_file uses strict=False, so missing head
keys are left at their random initialisation.

Usage:
    python tools/process_tools/filter_pretrained_for_backbone.py \
        --input  /path/to/kitti_pretrained.pth \
        --output /path/to/kitti_backbone_only.pth
"""

import argparse
import torch
from pathlib import Path

HEAD_PREFIXES = [
    'dense_head.conv_cls',
    'dense_head.conv_box',
    'dense_head.conv_dir_cls',
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',  required=True, help='source checkpoint (.pth)')
    parser.add_argument('--output', required=True, help='destination checkpoint (.pth)')
    args = parser.parse_args()

    ckpt = torch.load(args.input, map_location='cpu')
    ms   = ckpt['model_state']

    removed, kept = [], []
    filtered = {}
    for k, v in ms.items():
        if any(k.startswith(p) for p in HEAD_PREFIXES):
            removed.append(k)
        else:
            filtered[k] = v
            kept.append(k)

    ckpt['model_state'] = filtered
    torch.save(ckpt, args.output)

    print('[filter_pretrained_for_backbone]')
    print(f'  input : {args.input}')
    print(f'  output: {args.output}')
    print(f'  kept  : {len(kept)} keys  (VFE + MAP_TO_BEV + BACKBONE_2D)')
    print(f'  removed ({len(removed)} keys):')
    for k in removed:
        print(f'    - {k}')


if __name__ == '__main__':
    main()
