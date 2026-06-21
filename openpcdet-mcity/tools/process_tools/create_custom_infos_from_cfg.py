#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import _init_path  # noqa: F401
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets.custom.custom_dataset import create_custom_infos


def main():
    parser = argparse.ArgumentParser(description='Create CustomDataset infos using OpenPCDet cfg inheritance.')
    parser.add_argument('--cfg_file', required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--data_path', default=None,
                        help='Optional dataset root path to override cfg.DATA_CONFIG.DATA_PATH')
    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)
    if args.data_path is not None:
        data_path = Path(args.data_path).expanduser().resolve()
    else:
        data_path = Path(cfg.DATA_CONFIG.DATA_PATH)
        if not data_path.is_absolute():
            data_path = (cfg.ROOT_DIR / data_path).resolve()

    create_custom_infos(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        data_path=data_path,
        save_path=data_path,
        workers=args.workers,
    )


if __name__ == '__main__':
    main()
