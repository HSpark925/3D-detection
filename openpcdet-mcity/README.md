# openpcdet-mcity

A [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) workspace extended for
training LiDAR 3D object detectors (PointPillars / PV-RCNN / SECOND) on a mix
of CARLA-simulated Mcity data and real LiDAR recordings, with a focus on
detecting traffic barrels as a custom object class.

This is the detection-training side of a pipeline whose data-collection half
lives in [`../carla-mcity`](../carla-mcity). The base framework (`pcdet/`,
`tools/train.py`, `tools/test.py`, ...) is upstream OpenPCDet (see
[`docs/OPENPCDET_UPSTREAM_README.md`](docs/OPENPCDET_UPSTREAM_README.md) for
the original project README, model zoo, and citation); the custom additions
below are what this project adds on top of it.

## What was added/changed

- **`pcdet/datasets/custom/custom_dataset.py`** — substantially extended
  (678 lines changed) to support multi-source co-training: tagged sample
  prefixes (`sim_*`, `simcp_*`, `real_*`, `kitti_*`), per-source class
  remapping, and a class-aware weighted sampler so the real/sim/class ratio
  in each training batch can be controlled independently of raw dataset size.
- **`pcdet/datasets/__init__.py`**, **`pcdet/config.py`**,
  **`pcdet/models/backbones_3d/spconv_backbone.py`**,
  **`pcdet/models/dense_heads/__init__.py`**,
  **`pcdet/models/dense_heads/target_assigner/anchor_generator.py`** — wiring
  for the custom dataset/sampler and minor compatibility fixes.
- **`tools/train.py`**, **`tools/train_utils/train_utils.py`**,
  **`tools/test.py`** — support for the weighted sampler and extra logging.
- **`final_sim_real_pointpillars_custom_objects_guide.md`** — write-up of the
  sim+real co-training approach (adapting a batch-level `alpha`-weighted
  sim/real loss mixing strategy from the literature to OpenPCDet's
  epoch-based training loop).

### `tools/process_tools/` — dataset preparation pipeline
- `collect_carla_barrels.py`, `convert_pcd_to_custom_dataset.py`,
  `convert_to_submission.py`, `create_custom_infos_from_cfg.py`,
  `create_integrated_database.py` — turn raw collected point clouds/labels
  (from `carla-mcity/data_collection`) into OpenPCDet `.pkl` info files.
- `prepare_cotrain_dataset.py` ... `prepare_cotrain_v7_allclass_dataset.py` —
  successive iterations of the sim+real co-training dataset builder, ending in
  v7: combines CARLA barrel-only, CARLA car/pedestrian, real barrel, and KITTI
  data with instance-level class balancing instead of frame subsampling.
- `merge_custom_datasets.py`, `make_mixed_train_pkl.py`, `rebalance_dataset.py` —
  dataset merging/rebalancing utilities.
- `filter_visible_custom_dataset.py`, `normalize_barrel_labels.py`,
  `check_barrel_props.py`, `verify_barrel_lidar.py` — label QA/cleanup for the
  barrel class.
- `filter_pretrained_for_backbone.py` — strips a pretrained checkpoint down to
  backbone-only weights for fine-tuning on the custom class set.
- `eval_cotrain_real_val.py`, `validate_benchmark_predictions.py` — held-out
  real-data evaluation and prediction sanity checks.
- `generate_mcity_layout.py`, `package_carla_vis_data.py`,
  `package_sanity_check.py`, `package_vis_data.py` — visualization/QA exports.
- `generate_pseudo_labels_gps.py`, `lidar_pred_to_gps.py`,
  `upload_to_segments.py`, `upload_segments_day1.py` — GPS-referenced
  pseudo-labeling and upload to [Segments.ai](https://segments.ai/) for
  human-in-the-loop label review.
- **`barrel_label_pipeline/`** — staged pipeline for auto-labeling barrels in
  real LiDAR recordings: `00_validate.py` (coordinate-alignment check) →
  Segments.ai annotation export → `03_project_and_score.py` →
  `04_consistency_filter.py` (temporal consistency) →
  `05_export_openpcdet.py`, orchestrated by `run_pipeline.sh`.

### `tools/` — inference, export, visualization
- `infer_custom.py` — run a trained checkpoint over a custom dataset split.
- `infer_pcd_bev_video.py` — render BEV video of point cloud + predicted boxes.
- `visualize_saved_predictions.py`, `visualize_npz.py` — inspect saved predictions.
- `export_onnx_pointpillar.py` — export a PointPillars checkpoint to two ONNX
  graphs (`pfe.onnx` for the pillar feature encoder, `rpn.onnx` for the
  backbone/anchor head) for downstream TensorRT deployment.
- `build_trt_plan.sh` — builds a TensorRT engine from the exported ONNX.
- `scripts/` — SLURM batch scripts (`*.sbatch`) and shell drivers for
  dataset prep, training, distributed train/test, and inference, used on an
  HPC cluster.

### `tools/cfgs/custom_models/`, `tools/cfgs/dataset_configs/custom_dataset.yaml`, `tools/cfgs/pseudo_label/`
Model and dataset configs for the Mcity barrel class and its successive
anchor/sampling experiments (`pointpillar_mcity*.yaml`, `pointpillar_carla.yaml`),
plus the pseudo-label config used by the GPS pseudo-labeling scripts.

### `run_prepare_v4.sh`, `run_train_v4.sh`, `run_train.sh`
Top-level drivers chaining dataset preparation and training for a given
co-training dataset version.

## Setup

Follow upstream OpenPCDet installation (`docs/INSTALL.md`) to build `pcdet`'s
CUDA ops, then point a `custom_dataset.yaml` (see `tools/cfgs/dataset_configs/`)
at data produced by [`../carla-mcity`](../carla-mcity) and/or
`tools/process_tools/prepare_cotrain_v7_allclass_dataset.py`.

Datasets, training outputs, and checkpoints are intentionally not included in
this repo — only the framework and the custom data/training/inference code.
