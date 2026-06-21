# BuckeyeAutoDrive Perception — CARLA Mcity Digital Twin → LiDAR 3D Object Detection

End-to-end pipeline for LiDAR-based 3D object detection built around a CARLA
simulation of the [Mcity](https://mcity.umich.edu/) test facility: synthetic
LiDAR/label data is collected in CARLA, converted into KITTI-style training
data, and used to train and evaluate PointPillars-based detectors with
[OpenPCDet](https://github.com/open-mmlab/OpenPCDet), including a sim+real
co-training setup.

This repo holds the data-collection / simulation side, the
detection-training side, and a 2D labeling toolkit as sub-projects:

- **[`carla-mcity/`](carla-mcity/)** — CARLA scripts for spawning objects
  (traffic barrels) in the Mcity digital twin, collecting synchronized LiDAR
  point clouds + 3D bounding-box labels, generating road-network exports, and
  notes on integrating with a FAST-LIO SLAM stack.
- **[`openpcdet-mcity/`](openpcdet-mcity/)** — An [OpenPCDet](https://github.com/open-mmlab/OpenPCDet)
  workspace extended with a custom dataset pipeline, sim/real co-training
  dataset preparation, inference/visualization/export tooling, and a barrel
  auto-labeling pipeline for real LiDAR recordings.
- **[`label_2d/`](label_2d/)** — CPU-only 2D labeling toolkit: dataset
  assembly, review-bundle building, an offline review web tool, and
  label/video rendering.

## Pipeline overview

```
CARLA (Mcity map)
  -> spawn objects + LiDAR sensor (carla-mcity/data_collection)
  -> per-frame point clouds (.bin) + 3D box labels (.txt)
  -> KITTI-style custom dataset conversion (openpcdet-mcity/tools/process_tools)
  -> sim + real co-training dataset mixing (prepare_cotrain_*.py)
  -> PointPillars training / eval (OpenPCDet, custom_dataset configs)
  -> inference, BEV video export, ONNX/TensorRT export (openpcdet-mcity/tools)
```

See each sub-project's README for setup and usage details.
