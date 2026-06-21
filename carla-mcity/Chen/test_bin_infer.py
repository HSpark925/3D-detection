import _init_path
import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import torch

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import DatasetTemplate
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils


class BinInferenceDataset(DatasetTemplate):
    def __init__(
        self,
        dataset_cfg,
        class_names,
        root_path,
        ext='.bin',
        logger=None,
        inverse_x=False,
        swap_xy=False,
        intensity_col=3,
    ):
        super().__init__(
            dataset_cfg=dataset_cfg,
            class_names=class_names,
            training=False,
            root_path=root_path,
            logger=logger,
        )
        self.root_path = root_path
        self.ext = ext
        self.inverse_x = inverse_x
        self.swap_xy = swap_xy
        self.intensity_col = int(intensity_col)
        if root_path.is_dir():
            self.sample_file_list = sorted(glob.glob(str(root_path / f'*{ext}')))
        else:
            self.sample_file_list = [str(root_path)]
    
    def __len__(self):
        return len(self.sample_file_list)

    def __getitem__(self, index):
        sample_path = self.sample_file_list[index]
        if self.ext == '.bin':
            points = np.fromfile(sample_path, dtype=np.float32).reshape(-1, 4)
        elif self.ext == '.npy':
            points = np.load(sample_path)
        else:
            raise NotImplementedError(f'Unsupported extension: {self.ext}')

        # Build explicit [x, y, z, intensity] to avoid silently dropping/using the wrong intensity column.
        if points.ndim != 2 or points.shape[1] < 4:
            raise ValueError(f'Expected points shape [N, >=4], got {points.shape} from {sample_path}')
        if self.intensity_col < 0 or self.intensity_col >= points.shape[1]:
            raise ValueError(
                f'intensity_col={self.intensity_col} is out of range for points shape {points.shape} from {sample_path}'
            )

        points = np.stack(
            [
                points[:, 0],
                points[:, 1],
                points[:, 2],
                points[:, self.intensity_col],
            ],
            axis=1,
        ).astype(np.float32, copy=False)

        

        if self.swap_xy:
            points[:, [0, 1]] = points[:, [1, 0]]
        if self.inverse_x:
            points[:, 0] = -points[:, 0]
        # set range of x,y,z , x
        # vp.min_range = nvtype::Float3(0, -39.68f, -3.0);
        # vp.max_range = nvtype::Float3(69.12f, 39.68f, 1.0);
        # vp.voxel_size = nvtype::Float3(0.16f, 0.16f, 4.0f);
        points[:, 0] = np.clip(points[:, 0], -69.12, 69.12)
        points[:, 1] = np.clip(points[:, 1], -39.68, 39.68)
        points[:, 2] = np.clip(points[:, 2], -3.0, 1.0)
        # set intensity from 0 to 1 with in/max_intensity
        max_intensity = points[:, 3].max() if points[:, 3].max() > 0 else 1.0
        points[:, 3] = np.clip(points[:, 3] / max_intensity, 0, 1.0)

        input_dict = {
            'points': points,
            'frame_id': index,
        }
        data_dict = self.prepare_data(data_dict=input_dict)
        data_dict['sample_path'] = sample_path
        return data_dict


def parse_config():
    parser = argparse.ArgumentParser(description='Run inference for .bin/.npy point cloud files')
    parser.add_argument(
        '--cfg_file',
        type=str,
        default='tools/cfgs/kitti_models/pointpillar_dyo_3.yaml',
        help='model config path',
    )
    parser.add_argument(
        '--data_path',
        type=str,
        required=True,
        help='point cloud file path or directory',
    )
    parser.add_argument('--ckpt', type=str, required=True, help='checkpoint path')
    parser.add_argument('--ext', type=str, default='.bin', help='input extension: .bin or .npy')
    parser.add_argument('--inverse_x', action='store_true', help='inverse x coordinate for all points')
    parser.add_argument('--inverse_y', action='store_true', help='inverse y coordinate for all points')
    parser.add_argument('--swap_xy', action='store_true', help='swap x and y coordinates for all points')
    parser.add_argument(
        '--intensity_col',
        type=int,
        default=3,
        help='column index used as intensity when input has >=4 features (default: 3)',
    )
    parser.add_argument('--start_frame', type=int, default=0, help='start processing from this frame index')
    parser.add_argument('--num_frames', type=int, default=-1, help='number of frames to process (-1 means all)')
    parser.add_argument('--score_thresh', type=float, default=0.1, help='score threshold')
    parser.add_argument('--max_boxes', type=int, default=1000, help='max number of boxes per sample')
    parser.add_argument('--save_json', type=str, default=None, help='optional json output path')
    parser.add_argument(
        '--save_txt',
        type=str,
        default=None,
        help='optional txt output path (single file) or directory (multiple files)',
    )
    parser.add_argument('--cpu', action='store_true', help='run inference on CPU')

    args = parser.parse_args()
    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.MODEL.POST_PROCESSING.SCORE_THRESH = float(args.score_thresh)
    return args, cfg


def decode_one_prediction(pred_dict, class_names, score_thresh, max_boxes):
    scores = pred_dict['pred_scores'].detach().cpu().numpy()
    boxes = pred_dict['pred_boxes'].detach().cpu().numpy()
    labels = pred_dict['pred_labels'].detach().cpu().numpy()

    keep = scores >= score_thresh
    scores = scores[keep]
    boxes = boxes[keep]
    labels = labels[keep]

    if scores.shape[0] > 0:
        order = np.argsort(-scores)
        order = order[:max_boxes]
        scores = scores[order]
        boxes = boxes[order]
        labels = labels[order]

    results = []
    for score, box, label in zip(scores, boxes, labels):
        class_idx = int(label) - 1
        class_name = class_names[class_idx] if 0 <= class_idx < len(class_names) else str(int(label))
        results.append(
            {
                'label': int(label),
                'class_name': class_name,
                'score': float(score),
                'box': [float(x) for x in box.tolist()],
            }
        )
    return results


def write_txt_results(dets, txt_path):
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    with open(txt_path, 'w', encoding='utf-8') as f:
        for det in dets:
            box = det['box']
            if len(box) < 7:
                continue
            values = [
                f'{box[0]:.9f}',
                f'{box[1]:.9f}',
                f'{box[2]:.9f}',
                f'{box[3]:.9f}',
                f'{box[4]:.9f}',
                f'{box[5]:.9f}',
                f'{box[6]:.9f}',
                str(det['label']),
                f"{det['score']:.9f}",
            ]
            f.write(' '.join(values) + '\n')


def resolve_txt_output_path(save_txt, sample_path, total_samples):
    if save_txt is None:
        return None

    save_path = Path(save_txt)
    if total_samples == 1:
        if save_path.suffix.lower() == '.txt':
            return save_path
        return save_path / (Path(sample_path).stem + '.txt')

    if save_path.suffix.lower() == '.txt':
        return save_path.parent / f'{Path(sample_path).stem}.txt'
    return save_path / f'{Path(sample_path).stem}.txt'


def summarize_by_class(dets, class_names):
    summary = {name: {'count': 0, 'max_score': 0.0} for name in class_names}
    for det in dets:
        name = det['class_name']    
        if name not in summary:
            summary[name] = {'count': 0, 'max_score': 0.0}
        summary[name]['count'] += 1
        if det['score'] > summary[name]['max_score']:
            summary[name]['max_score'] = det['score']
    return summary


def main():
    args, cfg = parse_config()
    logger = common_utils.create_logger()
    logger.info('-----------------BIN Inference Test-------------------------')

    root_path = Path(args.data_path)
    dataset = BinInferenceDataset(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        root_path=root_path,
        ext=args.ext,
        logger=logger,
        inverse_x=args.inverse_x,
        swap_xy=args.swap_xy,
        intensity_col=args.intensity_col,
    )

    if len(dataset) == 0:
        raise FileNotFoundError(f'No input files found in {root_path} with extension {args.ext}')

    total_samples = len(dataset)
    start_idx = max(0, args.start_frame)
    if start_idx >= total_samples:
        raise ValueError(f'start_frame ({args.start_frame}) is out of range, total samples={total_samples}')

    if args.num_frames < 0:
        end_idx = total_samples
    else:
        end_idx = min(total_samples, start_idx + args.num_frames)

    selected_indices = list(range(start_idx, end_idx))
    logger.info(
        f'Total samples: {total_samples}, processing {len(selected_indices)} frame(s) from index {start_idx} to {end_idx - 1}'
    )
    logger.info(f'Point feature mapping: x=0, y=1, z=2, intensity={args.intensity_col}')

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=args.cpu)

    model.eval()

    if not args.cpu:
        model.cuda()

    all_outputs = []
    with torch.no_grad():
        for run_idx, data_idx in enumerate(selected_indices):
            data_dict = dataset[data_idx]
            sample_path = data_dict.pop('sample_path')

            batch_dict = dataset.collate_batch([data_dict])
            if args.cpu:
                # Ensure tensors stay on CPU for CPU inference.
                pass
            else:
                load_data_to_gpu(batch_dict)
            pred_dicts, _ = model.forward(batch_dict)

            dets = decode_one_prediction(
                pred_dicts[0],
                class_names=cfg.CLASS_NAMES,
                score_thresh=args.score_thresh,
                max_boxes=args.max_boxes,
            )

            logger.info(f'[{run_idx + 1}/{len(selected_indices)}] (frame={data_idx}) {sample_path}')
            if len(dets) == 0:
                logger.info('  No detections above threshold')
            else:
                for det_id, det in enumerate(dets, 1):
                    box_str = ', '.join(f'{v:.3f}' for v in det['box'])
                    logger.info(
                        f"  {det_id:03d} | class={det['class_name']} | score={det['score']:.4f} | box=[{box_str}]"
                    )
            # class_summary = summarize_by_class(dets, cfg.CLASS_NAMES)
            # summary_str = ' | '.join(
            #     [
            #         f"{name}:cnt={class_summary[name]['count']},max={class_summary[name]['max_score']:.3f}"
            #         for name in cfg.CLASS_NAMES
            #     ]
            # )
            # logger.info(f'  class_summary => {summary_str}')

            all_outputs.append(
                {
                    'sample_path': sample_path,
                    'num_detections': len(dets),
                    'detections': dets,
                }
            )

            txt_output_path = resolve_txt_output_path(args.save_txt, sample_path, len(selected_indices))
            if txt_output_path is not None:
                write_txt_results(dets, txt_output_path)
                logger.info(f'Saved txt results to: {txt_output_path}')

    if args.save_json:
        save_path = Path(args.save_json)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(all_outputs, f, ensure_ascii=False, indent=2)
        logger.info(f'Saved json results to: {save_path}')

    logger.info('Inference test done.')


if __name__ == '__main__':
    main()