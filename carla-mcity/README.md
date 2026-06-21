# carla-mcity

CARLA simulation scripts for generating synthetic LiDAR + 3D bounding-box
training data from a digital twin of the [Mcity](https://mcity.umich.edu/)
test facility, built on **CARLA 0.9.12**.

This is the data-collection side of a pipeline whose detection-training half
lives in [`../openpcdet-mcity`](../openpcdet-mcity).

## What's here

### `data_collection/`
- `launch_carla_mcity.sh` — boots the CARLA server with the Mcity map.
- `check_carla_ready.py` — waits for the server/world to be ready before a run starts.
- `collect_mcity_bbox_bin_20k.py` — main collector: drives a LiDAR sensor through
  the Mcity world, dumps `velodyne/*.bin` (float32 Nx4 point clouds) and
  `labels/*.txt` (KITTI-like `class h w l x y z yaw`) plus run `metadata.json`.
- `spawn_barrels_preview.py`, `generate_mcity_barrel_csv.py`,
  `generate_anchor_barrel_wall_csv.py`, `generate_anchor_barrels.sh` /
  `generate_anchor_barrels_v3.sh` — place traffic-barrel objects at scripted
  or randomized anchor positions around the map and export their layout to CSV
  (`mcity_barrels.csv`, `mcity_anchor_barrels_v2.csv`, `mcity_anchor_barrels_v3.csv`)
  for reproducible collection runs.
- `preview_anchor_barrels.sh`, `print_spectator_pose.py` — utilities for
  visually checking barrel placement and camera framing before a full run.
- `run_mcity_collection_to_training.sh`, `run_anchor_v2_collection_setup.sh` —
  drive a full collection run and hand the output to the OpenPCDet dataset
  conversion step.
- `prepare_openpcdet_mcity.py`, `prepare_chen_kitti_dyo_mcity.py`,
  `make_lidar_bev_video.py` — convert collected runs into OpenPCDet-style
  custom datasets and render BEV (bird's-eye-view) preview videos.
- `openpcdet_templates/` — starter OpenPCDet config templates
  (`pointpillar_mcity.yaml`, `mcity_custom_dataset.yaml`, etc.) matching the
  data this collector produces.

### `tools/process_tools/`
- `test_mcity_teleport_collect.py` — teleport-based collection variant used to
  sanity-check the LiDAR + barrel setup on the Mcity map (no GUI required).
- `bin2vtp.py` — converts collected `.bin` point clouds to ParaView `.vtp` for
  inspection.

### `Chen/`
Standalone PointRCNN-style detector/dataset/training scripts (`kitti_dyo_dataset.py`,
`detector3d_template.py`, `train.py`, `test_bin_infer.py`) from an earlier
experiment adapting a KITTI "dynamic object" dataset class to Mcity data —
kept for reference alongside the OpenPCDet-based pipeline.

### `paraview_exports/`
Mcity road-network centerline exports (`mcity_roads_centerlines*.vtp`) used for
visualizing the map layout in ParaView alongside collected point clouds.

### `fast-lio-mapping-and-relocalization.md`
Interface spec for feeding simulator LiDAR/IMU data into a [FAST-LIO](https://github.com/hku-mars/FAST_LIO)
mapping + map-based relocalization stack (NDT/GICP against a prebuilt PCD map).

### `run_collect_v4.sh`
Top-level driver script for the v4 barrel-collection run (spawn layout → collect → convert).

## Requirements

- CARLA 0.9.12 server + Python API, with the Mcity map imported.
- Python 3.7 (matching the CARLA 0.9.12 `.egg`), `numpy`.
- A conda env exposing `libomp` for the CARLA Python API (see `launch_carla_mcity.sh`).

Paths to the CARLA install / conda env are read from environment variables in
the shell scripts (e.g. `CARLA_DIR`, `CARLA_PYTHON`) so they can be pointed at
any local CARLA setup.
