import os
# Must be set before any CUDA/torch import so the driver reads the correct device list
if not os.environ.get('CUDA_VISIBLE_DEVICES'):
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import argparse
import glob
import pickle
import re
from pathlib import Path

import numpy as np
import torch

import _init_path
from pcdet.config import cfg, cfg_from_list, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils
from pcdet.datasets import DatasetTemplate


class RawBinDataset(DatasetTemplate):
    def __init__(
        self, dataset_cfg, class_names, root_path, logger=None,
        ext='.bin', start_idx=0, start_frame_id=None, max_frames=None,
        frame_list_path=None, swap_xy=False
    ):
        super().__init__(
            dataset_cfg=dataset_cfg, class_names=class_names, training=False,
            root_path=root_path, logger=logger
        )
        self.root_path = Path(root_path)
        self.ext = ext
        self.swap_xy = swap_xy

        data_file_list = glob.glob(str(self.root_path / f'*{self.ext}')) if self.root_path.is_dir() else [str(self.root_path)]
        data_file_list.sort()

        if frame_list_path is not None:
            allowed = set(Path(frame_list_path).read_text().splitlines())
            data_file_list = [f for f in data_file_list if Path(f).stem in allowed]

        if start_frame_id is not None:
            start_frame_id = str(start_frame_id)
            start_pos = None
            for pos, filename in enumerate(data_file_list):
                if Path(filename).stem >= start_frame_id:
                    start_pos = pos
                    break
            data_file_list = [] if start_pos is None else data_file_list[start_pos:]

        if start_idx:
            data_file_list = data_file_list[start_idx:]
        if max_frames is not None:
            data_file_list = data_file_list[:max_frames]

        self.sample_file_list = data_file_list

    def __len__(self):
        return len(self.sample_file_list)

    @staticmethod
    def _load_pcd(path):
        """Read binary PCD and return (N,4) float32 array [x,y,z,intensity]."""
        with open(path, 'rb') as f:
            header = {}
            while True:
                line = f.readline().decode('utf-8', errors='replace').strip()
                if line == 'DATA binary':
                    break
                if line.startswith('#') or not line:
                    continue
                key, *vals = line.split()
                header[key] = vals
            data = f.read()

        fields  = header['FIELDS']
        sizes   = [int(s) for s in header['SIZE']]
        types   = header['TYPE']
        n_pts   = int(header['POINTS'][0])

        dtype_map = {'F': 'f', 'U': 'u', 'I': 'i'}
        dt = np.dtype([(f, f'{dtype_map[t]}{s}')
                       for f, s, t in zip(fields, sizes, types)])
        arr = np.frombuffer(data[:n_pts * dt.itemsize], dtype=dt)

        xyz_i = np.stack([
            arr['x'].astype(np.float32),
            arr['y'].astype(np.float32),
            arr['z'].astype(np.float32),
            arr['intensity'].astype(np.float32) if 'intensity' in arr.dtype.names else np.zeros(n_pts, np.float32),
        ], axis=1)
        return xyz_i

    def __getitem__(self, index):
        sample_path = Path(self.sample_file_list[index])
        if self.ext == '.bin':
            points = np.fromfile(sample_path, dtype=np.float32).reshape(-1, 4)
        elif self.ext == '.npy':
            points = np.load(sample_path).astype(np.float32)
        elif self.ext == '.pcd':
            points = self._load_pcd(sample_path)
        else:
            raise NotImplementedError

        if self.swap_xy:
            points[:, [0, 1]] = points[:, [1, 0]]
        # normalize intensity to [0,1]
        max_i = points[:, 3].max()
        if max_i > 1.0:
            points[:, 3] = np.clip(points[:, 3] / max_i, 0, 1.0)

        input_dict = {
            'points': points,
            'frame_id': sample_path.stem,
        }
        return self.prepare_data(data_dict=input_dict)


def parse_config():
    parser = argparse.ArgumentParser(description='Run inference and save predictions without evaluation metrics')
    parser.add_argument('--cfg_file', type=str, required=True)
    parser.add_argument('--ckpt', type=str, default=None)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--data_path', type=str, default=None,
                        help='optional raw point cloud file or directory; bypasses dataset infos')
    parser.add_argument('--ext', type=str, default='.bin')
    parser.add_argument('--start_idx', type=int, default=0,
                        help='skip this many sorted samples before inference')
    parser.add_argument('--start_frame_id', type=str, default=None,
                        help='start from the first sorted sample whose file stem is >= this value')
    parser.add_argument('--max_frames', type=int, default=None,
                        help='limit number of frames to infer')
    parser.add_argument('--frame_list', type=str, default=None,
                        help='path to txt file with frame IDs to infer (one per line)')
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--score_thresh', type=float, default=None)
    parser.add_argument('--swap_xy', action='store_true', default=False)
    parser.add_argument('--set', dest='set_cfgs', default=None, nargs=argparse.REMAINDER)
    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)
    if args.set_cfgs is not None:
        cfg_from_list(args.set_cfgs, cfg)
    return args, cfg


def tensor_to_numpy(x):
    if hasattr(x, 'detach'):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def resolve_ckpt(ckpt_arg):
    """Return ckpt path; fall back to latest in same dir if the specified file is missing."""
    if ckpt_arg is None:
        raise ValueError('--ckpt is required (provide a path; missing-epoch fallback uses the same directory)')
    ckpt_path = Path(ckpt_arg)
    if ckpt_path.exists():
        return ckpt_path
    # Try to find latest checkpoint in the same directory
    ckpt_dir = ckpt_path.parent
    candidates = sorted(
        ckpt_dir.glob('checkpoint_epoch_*.pth'),
        key=lambda p: int(re.search(r'checkpoint_epoch_(\d+)', p.stem).group(1)),
    )
    if not candidates:
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}  (no fallback checkpoints in {ckpt_dir})')
    latest = candidates[-1]
    print(f'[INFO] Checkpoint {ckpt_path} not found — using latest: {latest}')
    return latest


def main():
    args, cfg = parse_config()
    logger = common_utils.create_logger()
    ckpt_path = resolve_ckpt(args.ckpt)
    output_dir = Path(args.output_dir)
    txt_dir = output_dir / 'txt'
    txt_dir.mkdir(parents=True, exist_ok=True)

    batch_size = args.batch_size or cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU
    if args.data_path is not None:
        dataset = RawBinDataset(
            dataset_cfg=cfg.DATA_CONFIG,
            class_names=cfg.CLASS_NAMES,
            root_path=Path(args.data_path),
            ext=args.ext,
            start_idx=args.start_idx,
            start_frame_id=args.start_frame_id,
            max_frames=args.max_frames,
            frame_list_path=args.frame_list,
            swap_xy=args.swap_xy,
            logger=logger
        )
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            pin_memory=True,
            num_workers=args.workers,
            shuffle=False,
            collate_fn=dataset.collate_batch,
            drop_last=False
        )
        logger.info('Total raw samples for inference: %d', len(dataset))
    else:
        dataset, dataloader, _ = build_dataloader(
            dataset_cfg=cfg.DATA_CONFIG,
            class_names=cfg.CLASS_NAMES,
            batch_size=batch_size,
            dist=False,
            workers=args.workers,
            logger=logger,
            training=False
        )

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    model.load_params_from_file(filename=str(ckpt_path), logger=logger, to_cpu=True)
    model.cuda()
    model.eval()

    all_preds = []
    class_counts = {name: 0 for name in cfg.CLASS_NAMES}

    with torch.no_grad():
        for batch_dict in dataloader:
            load_data_to_gpu(batch_dict)
            pred_dicts, _ = model.forward(batch_dict)
            frame_ids = batch_dict['frame_id']

            for frame_id, pred in zip(frame_ids, pred_dicts):
                boxes = tensor_to_numpy(pred['pred_boxes'])
                scores = tensor_to_numpy(pred['pred_scores'])
                labels = tensor_to_numpy(pred['pred_labels']).astype(np.int64)

                if args.score_thresh is not None:
                    keep = scores >= args.score_thresh
                    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]

                names = [cfg.CLASS_NAMES[label - 1] for label in labels]
                for name in names:
                    class_counts[name] += 1

                frame_pred = {
                    'frame_id': str(frame_id),
                    'name': np.asarray(names),
                    'score': scores,
                    'boxes_lidar': boxes,
                    'pred_labels': labels,
                }
                all_preds.append(frame_pred)

                with open(txt_dir / f'{frame_id}.txt', 'w') as f:
                    for name, score, box in zip(names, scores, boxes):
                        box_str = ' '.join(f'{v:.4f}' for v in box.tolist())
                        f.write(f'{name} {score:.6f} {box_str}\n')

    with open(output_dir / 'predictions.pkl', 'wb') as f:
        pickle.dump(all_preds, f)

    logger.info('Saved predictions: %s', output_dir / 'predictions.pkl')
    logger.info('Saved text predictions: %s', txt_dir)
    logger.info('Frames: %d', len(all_preds))
    logger.info('Prediction counts: %s', class_counts)


if __name__ == '__main__':
    main()
