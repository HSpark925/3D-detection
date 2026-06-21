# Mcity Dataset to OpenPCDet

OpenPCDet's custom dataset template expects:

```text
data/custom/
  ImageSets/train.txt
  ImageSets/val.txt
  points/000000.npy
  labels/000000.txt
```

Label format:

```text
x y z dx dy dz heading class_name
```

The CARLA collector stores labels as:

```text
class h w l x y z yaw
```

Use `prepare_openpcdet_mcity.py` to convert the dataset and flip CARLA's `y`
axis into the usual OpenPCDet LiDAR convention.
