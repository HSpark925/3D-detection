#!/usr/bin/env python3
"""
Export PointPillar checkpoint to two ONNX files:

  pfe.onnx  — PillarVFE
                inputs : voxels          [N, max_pts, 4]
                         voxel_num_points [N]
                         coords           [N, 4]   (batch_idx, z, y, x)
                output : pillar_features  [N, 64]

  rpn.onnx  — Backbone2D + AnchorHead (conv layers only, no NMS)
                input  : spatial_features [1, 64, 800, 800]
                outputs: cls_preds        [1, 400, 400, 18]
                         box_preds        [1, 400, 400, 42]
                         dir_cls_preds    [1, 400, 400, 12]

Between the two models you run the PointPillarScatter step on the vehicle
(CPU or CUDA): scatter pillar_features[i] into a zeros tensor at column
coords[i, 2]*800 + coords[i, 3].

Config: pointpillar_mcity_cotrain_v5_multiclass
  POINT_CLOUD_RANGE : [-80, -80, -6, 80, 80, 5]
  VOXEL_SIZE        : [0.2, 0.2, 11]
  Grid (nx, ny, nz) : 800 × 800 × 1
  Classes           : Car, Pedestrian, Barrel

Usage (from OpenPCDet_mcity_clean/tools/):
  python export_onnx_pointpillar.py \\
    --cfg_file  cfgs/custom_models/pointpillar_mcity_cotrain_v5_multiclass.yaml \\
    --ckpt      ../output/custom_models/pointpillar_mcity_cotrain_v5_multiclass/cotrain_v5_75_15_10/ckpt/checkpoint_epoch_80.pth \\
    --output_dir ../output/onnx_e80
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import _init_path  # noqa: F401  adds pcdet to sys.path
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.models import build_network
from pcdet.utils import common_utils


# ── minimal stub so build_network() doesn't need real data files ──────────────

class _PointFeatureEncoder:
    num_point_features = 4


class _FakeDataset:
    """Provides the dataset attributes that Detector3DTemplate.build_networks() reads."""

    def __init__(self, data_cfg):
        pc_range   = np.array(data_cfg.POINT_CLOUD_RANGE, dtype=np.float32)
        voxel_size = None
        for proc in data_cfg.DATA_PROCESSOR:
            if proc.NAME == 'transform_points_to_voxels':
                voxel_size = np.array(proc.VOXEL_SIZE, dtype=np.float32)
                break
        assert voxel_size is not None, "transform_points_to_voxels not found in DATA_PROCESSOR"

        self.class_names             = cfg.CLASS_NAMES
        self.point_cloud_range       = pc_range
        self.voxel_size              = voxel_size
        self.point_feature_encoder   = _PointFeatureEncoder()
        self.grid_size               = np.round(
            (pc_range[3:6] - pc_range[0:3]) / voxel_size
        ).astype(np.int64)
        self.depth_downsample_factor = None


# ── ONNX-friendly wrapper for PillarVFE ──────────────────────────────────────

class PFEWrapper(nn.Module):
    """
    Re-implements PillarVFE.forward() without the dynamic batch-split branch
    so the traced graph contains no Python control flow on tensor shapes.
    squeeze(1) is used instead of squeeze() to keep [N, 64] even for N=1.
    """

    def __init__(self, vfe):
        super().__init__()
        self.vfe = vfe
        # disable the >50 000-voxel split branch that would create a loop in the graph
        for pfn in self.vfe.pfn_layers:
            pfn.part = 10_000_000

    def forward(self, voxels: torch.Tensor,
                voxel_num_points: torch.Tensor,
                coords: torch.Tensor) -> torch.Tensor:
        """
        voxels          : [N, max_pts, 4]   float32
        voxel_num_points: [N]               int32
        coords          : [N, 4]            int32   (batch, z, y, x)
        → pillar_features [N, 64]           float32
        """
        vfe = self.vfe

        # relative offsets to pillar centroid (mean of all valid points)
        points_mean = voxels[:, :, :3].sum(dim=1, keepdim=True) / \
            voxel_num_points.to(dtype=voxels.dtype).view(-1, 1, 1)
        f_cluster = voxels[:, :, :3] - points_mean

        # offset to pillar grid-center
        f_center = torch.zeros_like(voxels[:, :, :3])
        f_center[:, :, 0] = voxels[:, :, 0] - (
            coords[:, 3].to(voxels.dtype).unsqueeze(1) * vfe.voxel_x + vfe.x_offset)
        f_center[:, :, 1] = voxels[:, :, 1] - (
            coords[:, 2].to(voxels.dtype).unsqueeze(1) * vfe.voxel_y + vfe.y_offset)
        f_center[:, :, 2] = voxels[:, :, 2] - (
            coords[:, 1].to(voxels.dtype).unsqueeze(1) * vfe.voxel_z + vfe.z_offset)

        features = torch.cat([voxels, f_cluster, f_center], dim=-1)  # [N, max_pts, 10]

        # zero-out padding points
        max_pts = features.shape[1]
        mask = (torch.arange(max_pts, device=features.device).unsqueeze(0)
                < voxel_num_points.unsqueeze(1)).unsqueeze(-1).to(features.dtype)
        features = features * mask

        for pfn in vfe.pfn_layers:
            features = pfn(features)                # [N, 1, 64]

        return features.squeeze(1)                  # [N, 64]


# ── ONNX-friendly wrapper for Backbone2D + AnchorHead conv layers ─────────────

class RPNWrapper(nn.Module):
    """
    backbone_2d  →  conv_cls / conv_box / conv_dir_cls
    No generate_predicted_boxes / NMS — do that on the vehicle.
    """

    def __init__(self, backbone_2d, dense_head):
        super().__init__()
        self.backbone_2d = backbone_2d
        self.conv_cls    = dense_head.conv_cls
        self.conv_box    = dense_head.conv_box
        self.conv_dir    = dense_head.conv_dir_cls

    def forward(self, spatial_features: torch.Tensor):
        """
        spatial_features : [1, 64, 800, 800]
        → cls_preds      : [1, 400, 400, 18]   logits (6 anchors × 3 classes)
           box_preds      : [1, 400, 400, 42]   residuals (6 anchors × 7)
           dir_cls_preds  : [1, 400, 400, 12]   direction (6 anchors × 2)
        """
        data = {'spatial_features': spatial_features}
        data = self.backbone_2d(data)
        x = data['spatial_features_2d']

        cls_preds = self.conv_cls(x).permute(0, 2, 3, 1).contiguous()
        box_preds = self.conv_box(x).permute(0, 2, 3, 1).contiguous()
        dir_preds = self.conv_dir(x).permute(0, 2, 3, 1).contiguous()
        return cls_preds, box_preds, dir_preds


# ── helpers ───────────────────────────────────────────────────────────────────

def export_pfe(model, max_voxels: int, max_pts: int, out_dir: Path, logger):
    pfe = PFEWrapper(model.vfe).cuda().eval()

    voxels    = torch.zeros(max_voxels, max_pts, 4,  dtype=torch.float32, device='cuda')
    num_pts   = torch.ones (max_voxels,              dtype=torch.int32,   device='cuda')
    coords    = torch.zeros(max_voxels, 4,           dtype=torch.int32,   device='cuda')

    out_path = str(out_dir / 'pfe.onnx')
    with torch.no_grad():
        torch.onnx.export(
            pfe,
            (voxels, num_pts, coords),
            out_path,
            opset_version=11,
            do_constant_folding=True,
            input_names =['voxels', 'voxel_num_points', 'coords'],
            output_names=['pillar_features'],
            dynamic_axes={
                'voxels'           : {0: 'num_voxels'},
                'voxel_num_points' : {0: 'num_voxels'},
                'coords'           : {0: 'num_voxels'},
                'pillar_features'  : {0: 'num_voxels'},
            },
        )
    logger.info('Saved  %s', out_path)


def export_rpn(model, nx: int, ny: int, out_dir: Path, logger):
    rpn = RPNWrapper(model.backbone_2d, model.dense_head).cuda().eval()

    bev = torch.zeros(1, 64, ny, nx, dtype=torch.float32, device='cuda')

    out_path = str(out_dir / 'rpn.onnx')
    with torch.no_grad():
        torch.onnx.export(
            rpn,
            (bev,),
            out_path,
            opset_version=11,
            do_constant_folding=True,
            input_names =['spatial_features'],
            output_names=['cls_preds', 'box_preds', 'dir_cls_preds'],
        )
    logger.info('Saved  %s', out_path)


# ── main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--cfg_file',   required=True)
    p.add_argument('--ckpt',       required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--max_voxels', type=int, default=40000)
    p.add_argument('--max_pts',    type=int, default=32)
    return p.parse_args()


def main():
    args = parse_args()
    cfg_from_yaml_file(args.cfg_file, cfg)
    logger = common_utils.create_logger()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = _FakeDataset(cfg.DATA_CONFIG)
    logger.info('Grid size (nx, ny, nz): %s', dataset.grid_size)

    model = build_network(
        model_cfg=cfg.MODEL,
        num_class=len(cfg.CLASS_NAMES),
        dataset=dataset,
    )
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=True)
    model.cuda().eval()

    nx, ny = int(dataset.grid_size[0]), int(dataset.grid_size[1])

    logger.info('=== Exporting pfe.onnx  (max_voxels=%d, max_pts=%d) ===',
                args.max_voxels, args.max_pts)
    export_pfe(model, args.max_voxels, args.max_pts, out_dir, logger)

    logger.info('=== Exporting rpn.onnx  (BEV grid %d x %d) ===', nx, ny)
    export_rpn(model, nx, ny, out_dir, logger)

    logger.info('Done.  Output → %s', out_dir)
    logger.info('')
    logger.info('On the vehicle, run scatter between pfe and rpn:')
    logger.info('  bev = zeros(1, 64, %d, %d)', ny, nx)
    logger.info('  idx = coords[:, 2] * %d + coords[:, 3]', nx)
    logger.info('  bev[0, :, coords[:, 2], coords[:, 3]] = pillar_features.T')


if __name__ == '__main__':
    main()
