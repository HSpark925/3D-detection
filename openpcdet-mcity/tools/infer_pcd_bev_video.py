"""
Inference on raw PCD files → side-by-side BEV+image video.

Left  : Bird's-eye-view with points colored by height and predicted 3D boxes.
Right : Corresponding camera image (blackfly_0).

Usage example
-------------
cd tools
python infer_pcd_bev_video.py \
    --cfg_file cfgs/custom_models/pointpillar_mcity_cotrain_v5_multiclass.yaml \
    --ckpt /path/to/checkpoint_epoch_80.pth \
    --lidar_dir /path/to/ouster_points \
    --image_dir /path/to/blackfly_0 \
    --output_video output_bev.mp4 \
    --score_thresh 0.3 \
    --fps 10
"""
import argparse
import struct
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

import _init_path  # noqa: F401
from pcdet.config import cfg, cfg_from_yaml_file, cfg_from_list
from pcdet.datasets import DatasetTemplate
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils

# ──────────────────────────────────────────────────────────────────────────────
# PCD parsing
# ──────────────────────────────────────────────────────────────────────────────
_PCD_DTYPE = np.dtype([
    ('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4'),
    ('t', '<u4'), ('reflectivity', '<u2'), ('ring', '<u2'),
    ('ambient', '<u2'), ('range', '<u4'),
])


def read_pcd_xyzi(path: Path) -> np.ndarray:
    """Return (N,4) float32 array [x, y, z, intensity], skipping NaN points."""
    with open(path, 'rb') as f:
        while True:
            line = f.readline().decode('utf-8', errors='ignore').strip()
            if line.startswith('DATA'):
                break
        data = f.read()
    pts = np.frombuffer(data, dtype=_PCD_DTYPE)
    valid = np.isfinite(pts['x']) & np.isfinite(pts['y']) & np.isfinite(pts['z'])
    pts = pts[valid]
    xyzi = np.stack([pts['x'], pts['y'], pts['z'],
                     pts['intensity'].astype(np.float32)], axis=1)
    return xyzi.astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# OpenPCDet dataset wrapper
# ──────────────────────────────────────────────────────────────────────────────
class PcdDataset(DatasetTemplate):
    def __init__(self, dataset_cfg, class_names, lidar_dir: Path, logger=None):
        super().__init__(dataset_cfg=dataset_cfg, class_names=class_names,
                         training=False, root_path=lidar_dir, logger=logger)
        self.lidar_dir = lidar_dir
        self.pcd_files = sorted(lidar_dir.glob('*.pcd'))

    def __len__(self):
        return len(self.pcd_files)

    def __getitem__(self, index):
        path = self.pcd_files[index]
        points = read_pcd_xyzi(path)
        input_dict = {'points': points, 'frame_id': path.stem}
        return self.prepare_data(data_dict=input_dict)


# ──────────────────────────────────────────────────────────────────────────────
# BEV rendering helpers
# ──────────────────────────────────────────────────────────────────────────────
import matplotlib.cm as _mcm

# BGR colours per class (dark, visible on white background)
CLASS_COLORS = {
    'Car':        (0,   30, 220),   # red
    'Pedestrian': (30, 160,  30),   # dark green
    'Barrel':     (200,  60,   0),  # dark blue
}
DEFAULT_COLOR = (80, 80, 80)

# Point-cloud height range for colormap (metres)
Z_MIN, Z_MAX = -3.0, 3.0

# Plasma colormap LUT (256 × 3, BGR uint8) – pre-computed once
_PLASMA = (_mcm.get_cmap('plasma')(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)[:, ::-1]  # RGB→BGR


# Ego-centered BEV viewport (metres) — ego at center, symmetric in all directions
FWD_X_MIN, FWD_X_MAX = -30.0, 30.0
FWD_Y_MIN, FWD_Y_MAX = -30.0, 30.0


def _world_to_fwd_bev(x, y, bev_h, bev_w):
    """
    Forward-facing BEV pixel mapping.
      x (forward)  → row: x_max → top (row=0), x_min → bottom (row=bev_h)
      y (left)     → col: y_max → left (col=0), y_min → right (col=bev_w)
    """
    col = ((FWD_Y_MAX - y) / (FWD_Y_MAX - FWD_Y_MIN) * bev_w).astype(np.int32)
    row = ((FWD_X_MAX - x) / (FWD_X_MAX - FWD_X_MIN) * bev_h).astype(np.int32)
    return col, row


def render_bev(points: np.ndarray, pred_boxes: np.ndarray,
               pred_labels: np.ndarray, pred_scores: np.ndarray,
               class_names: list, pc_range: list,
               bev_h=800, bev_w=800, score_thresh=0.0) -> np.ndarray:
    """
    Forward-facing BEV (ego at bottom-center, forward = up).
    White background, plasma height gradient, heading arrows on boxes.

    points     : (N,4) x,y,z,intensity
    pred_boxes : (M,7) x,y,z,dx,dy,dz,heading
    pred_labels: (M,)  1-based
    pred_scores: (M,)
    """
    canvas = np.full((bev_h, bev_w, 3), 255, dtype=np.uint8)
    ego_col = int(bev_w / 2)
    ego_row = bev_h // 2

    # ── draw points with plasma height gradient ───────────────────────────────
    col, row = _world_to_fwd_bev(points[:, 0], points[:, 1], bev_h, bev_w)
    in_range = (col >= 0) & (col < bev_w) & (row >= 0) & (row < bev_h)
    col, row = col[in_range], row[in_range]
    z = points[in_range, 2]

    z_norm = np.clip((z - Z_MIN) / (Z_MAX - Z_MIN), 0.0, 1.0)
    lut_idx = (z_norm * 255).astype(np.uint8)
    canvas[row, col] = _PLASMA[lut_idx]

    # ── draw predicted boxes with heading arrow ───────────────────────────────
    for box, label, score in zip(pred_boxes, pred_labels, pred_scores):
        if score < score_thresh:
            continue
        class_name = class_names[int(label) - 1]
        color = CLASS_COLORS.get(class_name, DEFAULT_COLOR)

        cx, cy, dx, dy, heading = box[0], box[1], box[3], box[4], box[6]
        heading = heading + np.pi  # flip heading for display (sensor convention)
        cos_h, sin_h = np.cos(heading), np.sin(heading)

        # 4 corners in world coords
        half_dx, half_dy = dx / 2.0, dy / 2.0
        corners_local = np.array([
            [ half_dx,  half_dy],
            [-half_dx,  half_dy],
            [-half_dx, -half_dy],
            [ half_dx, -half_dy],
        ])
        rot = np.array([[cos_h, -sin_h], [sin_h, cos_h]])
        corners_world = corners_local @ rot.T + np.array([cx, cy])

        col_c, row_c = _world_to_fwd_bev(
            corners_world[:, 0], corners_world[:, 1], bev_h, bev_w,
        )
        pts_bev = np.stack([col_c, row_c], axis=1).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts_bev], isClosed=True, color=color, thickness=2)

        # heading arrow: center → heading direction
        arrow_len = max(half_dx, half_dy) * 1.3
        tip_x = cx + cos_h * arrow_len
        tip_y = cy + sin_h * arrow_len
        tip_col, tip_row = _world_to_fwd_bev(
            np.array([tip_x]), np.array([tip_y]), bev_h, bev_w,
        )
        ctr_col, ctr_row = _world_to_fwd_bev(
            np.array([cx]), np.array([cy]), bev_h, bev_w,
        )
        cv2.arrowedLine(
            canvas,
            (int(ctr_col[0]), int(ctr_row[0])),
            (int(tip_col[0]), int(tip_row[0])),
            color, thickness=2, tipLength=0.4,
        )

        # label + score
        tx = int(col_c.mean())
        ty = int(row_c.mean()) - 6
        cv2.putText(canvas, f'{class_name[:3]} {score:.2f}',
                    (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, color, 1, cv2.LINE_AA)

    # ── distance rings (concentric circles from ego center) ───────────────────
    px_per_m = bev_h / (FWD_X_MAX - FWD_X_MIN)
    for d_m in [10, 20, 30]:
        r_px = int(d_m * px_per_m)
        cv2.circle(canvas, (ego_col, ego_row), r_px, (200, 200, 200), 1)
        cv2.putText(canvas, f'{d_m}m', (ego_col + r_px + 2, ego_row - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (140, 140, 140), 1)
    # ego marker (center)
    cv2.drawMarker(canvas, (ego_col, ego_row), (0, 0, 0),
                   cv2.MARKER_TRIANGLE_UP, 14, 2)

    # ── height colorbar ────────────────────────────────────────────────────────
    bar_x0, bar_y0 = bev_w - 22, 20
    bar_h_px, bar_w_px = 160, 12
    for i in range(bar_h_px):
        t = 1.0 - i / bar_h_px
        idx = int(t * 255)
        color_bar = tuple(int(c) for c in _PLASMA[idx])
        cv2.rectangle(canvas,
                      (bar_x0, bar_y0 + i),
                      (bar_x0 + bar_w_px, bar_y0 + i + 1),
                      color_bar, -1)
    cv2.rectangle(canvas, (bar_x0, bar_y0),
                  (bar_x0 + bar_w_px, bar_y0 + bar_h_px), (80, 80, 80), 1)
    cv2.putText(canvas, f'{Z_MAX:.0f}m', (bar_x0 - 14, bar_y0 + 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (50, 50, 50), 1)
    cv2.putText(canvas, f'{Z_MIN:.0f}m', (bar_x0 - 14, bar_y0 + bar_h_px),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (50, 50, 50), 1)

    # ── class legend ──────────────────────────────────────────────────────────
    for i, (cname, c) in enumerate(CLASS_COLORS.items()):
        cv2.rectangle(canvas, (6, 6 + i * 20), (18, 18 + i * 20), c, -1)
        cv2.putText(canvas, cname, (22, 16 + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, c, 1, cv2.LINE_AA)

    # forward label (top edge)
    cv2.putText(canvas, 'FORWARD ↑', (ego_col - 32, 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (160, 160, 160), 1)

    return canvas


# ──────────────────────────────────────────────────────────────────────────────
# Arg parsing
# ──────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--cfg_file', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--lidar_dir', required=True)
    p.add_argument('--image_dir', required=True)
    p.add_argument('--output_video', default='bev_video.mp4')
    p.add_argument('--score_thresh', type=float, default=0.3)
    p.add_argument('--fps', type=int, default=10)
    p.add_argument('--bev_size', type=int, default=800,
                   help='BEV canvas width and height in pixels')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--batch_size', type=int, default=2)
    p.add_argument('--predictions_pkl', type=str, default=None,
                   help='skip inference and load saved predictions.pkl')
    p.add_argument('--set', dest='set_cfgs', default=None, nargs=argparse.REMAINDER)
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    cfg_from_yaml_file(args.cfg_file, cfg)
    if args.set_cfgs:
        cfg_from_list(args.set_cfgs, cfg)

    logger = common_utils.create_logger()
    lidar_dir = Path(args.lidar_dir)
    image_dir = Path(args.image_dir)

    pc_range = cfg.DATA_CONFIG.POINT_CLOUD_RANGE
    bev_s = args.bev_size

    # ── inference or load saved predictions ───────────────────────────────────
    if args.predictions_pkl is not None:
        import pickle
        logger.info('Loading predictions from %s', args.predictions_pkl)
        with open(args.predictions_pkl, 'rb') as f:
            raw = pickle.load(f)
        name_to_idx = {n: i + 1 for i, n in enumerate(cfg.CLASS_NAMES)}
        def _names_to_labels(names):
            import numpy as np
            return np.array([name_to_idx.get(n, 1) for n in names], dtype=np.int64)
        predictions = {p['frame_id']: (p['boxes_lidar'], p['score'],
                                       _names_to_labels(p['name'])) for p in raw}
        logger.info('Loaded %d predictions', len(predictions))
    else:
        dataset = PcdDataset(
            dataset_cfg=cfg.DATA_CONFIG,
            class_names=cfg.CLASS_NAMES,
            lidar_dir=lidar_dir,
            logger=logger,
        )
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=True,
            collate_fn=dataset.collate_batch,
            drop_last=False,
        )
        logger.info('Frames: %d', len(dataset))
        model = build_network(
            model_cfg=cfg.MODEL,
            num_class=len(cfg.CLASS_NAMES),
            dataset=dataset,
        )
        model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=True)
        model.cuda()
        model.eval()
        predictions = {}
        with torch.no_grad():
            for batch in dataloader:
                load_data_to_gpu(batch)
                pred_dicts, _ = model.forward(batch)
                for fid, pred in zip(batch['frame_id'], pred_dicts):
                    boxes  = pred['pred_boxes'].cpu().numpy()
                    scores = pred['pred_scores'].cpu().numpy()
                    labels = pred['pred_labels'].cpu().numpy().astype(np.int64)
                    predictions[str(fid)] = (boxes, scores, labels)
        logger.info('Inference done. Rendering video...')

    # ── build sorted frame list — only frames with both lidar AND camera ─────
    img_files  = {p.stem: p for p in sorted(image_dir.glob('*.png'))}
    pcd_files  = sorted(
        [p for p in lidar_dir.glob('*.pcd') if p.stem in img_files]
    )
    logger.info('Matched frames (lidar+camera): %d', len(pcd_files))

    # Determine video frame size from first image
    sample_img = cv2.imread(str(next(iter(img_files.values()))))
    img_h_orig, img_w_orig = sample_img.shape[:2]
    img_h_out = bev_s
    img_w_out = int(img_w_orig * bev_s / img_h_orig)
    frame_w = bev_s + img_w_out
    frame_h = bev_s

    out_path = Path(args.output_video)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(out_path), fourcc, args.fps, (frame_w, frame_h))

    for pcd_path in pcd_files:
        fid = pcd_path.stem

        # raw points for BEV background
        points = read_pcd_xyzi(pcd_path)

        boxes, scores, labels = predictions.get(fid, (
            np.zeros((0, 7), np.float32),
            np.zeros(0, np.float32),
            np.zeros(0, np.int64),
        ))

        bev_img = render_bev(
            points=points,
            pred_boxes=boxes,
            pred_labels=labels,
            pred_scores=scores,
            class_names=cfg.CLASS_NAMES,
            pc_range=pc_range,
            bev_h=bev_s, bev_w=bev_s,
            score_thresh=args.score_thresh,
        )

        # camera image
        cam_path = img_files.get(fid)
        if cam_path is not None:
            cam_img = cv2.imread(str(cam_path))
            cam_img = cv2.resize(cam_img, (img_w_out, img_h_out))
        else:
            cam_img = np.zeros((img_h_out, img_w_out, 3), dtype=np.uint8)
            cv2.putText(cam_img, f'No image {fid}', (20, img_h_out // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

        # overlay frame id
        cv2.putText(bev_img, f'Frame {fid}', (bev_s - 100, bev_s - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)

        frame = np.concatenate([bev_img, cam_img], axis=1)
        writer.write(frame)

    writer.release()
    logger.info('Video saved: %s', out_path)


if __name__ == '__main__':
    main()
