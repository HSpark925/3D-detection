import argparse
from pathlib import Path

import numpy as np

from visual_utils import open3d_vis_utils as V


DEFAULT_CLASSES = ['Car', 'Pedestrian', 'Barrel']
CLASS_ALIASES = {
    'TrafficBarrel': 'Barrel',
}


def parse_args():
    parser = argparse.ArgumentParser(description='Visualize saved OpenPCDet txt predictions with point clouds')
    parser.add_argument('--point_dir', type=str, required=True, help='Directory containing .bin or .npy point clouds')
    parser.add_argument('--pred_dir', type=str, required=True, help='Directory containing prediction .txt files')
    parser.add_argument('--frame_id', type=str, default=None, help='Single frame id, e.g. 017030')
    parser.add_argument('--frames_file', type=str, default=None, help='Optional ImageSets txt file to visualize in order')
    parser.add_argument('--label_dir', type=str, default=None, help='Optional directory containing GT label .txt files')
    parser.add_argument('--ext', type=str, default='.bin', choices=['.bin', '.npy'])
    parser.add_argument('--score_thresh', type=float, default=0.0)
    parser.add_argument('--classes', type=str, nargs='+', default=DEFAULT_CLASSES)
    return parser.parse_args()


def load_points(point_path, ext):
    if ext == '.bin':
        points = np.fromfile(point_path, dtype=np.float32)
        if points.size % 4 != 0:
            raise ValueError(f'Expected 4-float points in {point_path}, got {points.size} floats')
        return points.reshape(-1, 4)
    return np.load(point_path).astype(np.float32)


def load_pred_txt(pred_path, class_names, score_thresh):
    boxes, scores, labels = [], [], []
    if not pred_path.exists():
        return np.empty((0, 7), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int64)

    class_to_label = {name: i + 1 for i, name in enumerate(class_names)}
    with open(pred_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 9:
                continue
            name, score = CLASS_ALIASES.get(parts[0], parts[0]), float(parts[1])
            if score < score_thresh or name not in class_to_label:
                continue
            boxes.append([float(x) for x in parts[2:9]])
            scores.append(score)
            labels.append(class_to_label[name])

    return (
        np.asarray(boxes, dtype=np.float32).reshape(-1, 7),
        np.asarray(scores, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
    )


def load_gt_txt(label_path, class_names):
    boxes = []
    if label_path is None or not label_path.exists():
        return None

    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue

            name = CLASS_ALIASES.get(parts[0], parts[0])
            tail_name = CLASS_ALIASES.get(parts[-1], parts[-1])

            if name in class_names and len(parts) >= 15:
                h, w, length = [float(x) for x in parts[8:11]]
                x, y, z, yaw = [float(x) for x in parts[11:15]]
                boxes.append([x, y, z, length, w, h, yaw])
            elif name in class_names and len(parts) >= 8:
                h, w, length = [float(x) for x in parts[1:4]]
                x, y, z, yaw = [float(x) for x in parts[4:8]]
                boxes.append([x, y, z, length, w, h, yaw])
            elif tail_name in class_names and len(parts) >= 8:
                boxes.append([float(x) for x in parts[:7]])

    return np.asarray(boxes, dtype=np.float32).reshape(-1, 7)


def resolve_frame_ids(args):
    if args.frame_id:
        return [args.frame_id]
    if args.frames_file:
        with open(args.frames_file, 'r') as f:
            return [line.strip() for line in f if line.strip()]

    pred_dir = Path(args.pred_dir)
    return [path.stem for path in sorted(pred_dir.glob('*.txt'))]


def main():
    args = parse_args()
    point_dir = Path(args.point_dir)
    pred_dir = Path(args.pred_dir)
    label_dir = Path(args.label_dir) if args.label_dir else None

    for frame_id in resolve_frame_ids(args):
        point_path = point_dir / f'{frame_id}{args.ext}'
        pred_path = pred_dir / f'{frame_id}.txt'
        label_path = label_dir / f'{frame_id}.txt' if label_dir else None

        if not point_path.exists():
            print(f'Skip {frame_id}: missing point cloud {point_path}')
            continue

        points = load_points(point_path, args.ext)
        pred_boxes, pred_scores, pred_labels = load_pred_txt(pred_path, args.classes, args.score_thresh)
        gt_boxes = load_gt_txt(label_path, args.classes)

        print(f'{frame_id}: points={len(points)} preds={len(pred_boxes)}')
        V.draw_scenes(
            points=points,
            gt_boxes=gt_boxes,
            ref_boxes=pred_boxes,
            ref_scores=pred_scores,
            ref_labels=pred_labels,
        )


if __name__ == '__main__':
    main()
