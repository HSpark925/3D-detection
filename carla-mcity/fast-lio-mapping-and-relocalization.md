# FAST-LIO Mapping and Relocalization Interface Requirements

This document describes the data requirements for the current FAST-LIO mapping and map-based relocalization stack in `perception_slam`. It is intended for simulator and data-provider integration. It intentionally does not describe how to build maps, run commands, or operate the system.

The simulator should provide only the required raw sensor topics. FAST-LIO odometry, registered scans, map-to-odom correction, and final SLAM output are generated internally by this stack.

## System Summary

The stack has two modes of use:

- **FAST-LIO mapping/local odometry**: consumes LiDAR point clouds and LiDAR IMU, then produces local odometry and registered scans in the `camera_init` frame.
- **Map-based relocalization**: consumes the same FAST-LIO outputs plus a prebuilt georeferenced PCD map, then estimates the transform from `map` to `camera_init` using NDT or GICP.

The main frame relationship is:

```text
map
  -> camera_init      estimated by NDT/GICP relocalization
      -> body         estimated continuously by FAST-LIO
```

FAST-LIO is local. GPS/ENU alignment is handled by a prebuilt georeferenced map and, optionally, GPS+vehicle IMU initialization.

## Required Input Topics

### Required for FAST-LIO

These topics are mandatory for FAST-LIO mapping and online relocalization.

| Topic | Type | Required content |
|---|---|---|
| `/ouster/points` | `sensor_msgs/msg/PointCloud2` | Ouster-style point cloud with per-point fields listed below. |
| `/ouster/imu` | `sensor_msgs/msg/Imu` | LiDAR IMU angular velocity and linear acceleration. |

The `/ouster/points` message must provide these point fields:

| Field | Type expectation | Purpose |
|---|---|---|
| `x`, `y`, `z` | float | Point position in the LiDAR frame. |
| `intensity` | float-compatible | Point intensity. |
| `t` | unsigned integer | Per-point time offset. Current Ouster config expects nanoseconds. |
| `ring` | unsigned integer | Laser scan line index. |
| `reflectivity` | unsigned integer | Ouster point field, required by the current parser. |
| `ambient` | unsigned integer | Ouster point field, required by the current parser. |
| `range` | unsigned integer | Ouster point field, required by the current parser. |

The `/ouster/imu` message must provide:

| Field | Requirement |
|---|---|
| `header.stamp` | Same time base as `/ouster/points`. |
| `angular_velocity` | Required. |
| `linear_acceleration` | Required. |
| `orientation` | Not required by FAST-LIO; may be left unset if unavailable. |

### Required for Georeferenced Relocalization

These topics are required only when the system should initialize against a georeferenced map and publish globally meaningful position.

| Topic | Type | Required content |
|---|---|---|
| `/gps` | `gps_msgs/msg/GPSFix` | Latitude, longitude, altitude, and valid timestamps. |
| `/imu` | `sensor_msgs/msg/Imu` | Vehicle/body IMU orientation quaternion for yaw initialization. |

The `/gps` message should provide:

| Field | Requirement |
|---|---|
| `latitude` | Required. |
| `longitude` | Required. |
| `altitude` | Required if vertical georeference is needed; otherwise still preferred. |
| `speed` | Recommended for map georeference quality filtering. |
| `err_horz` | Recommended for rejecting poor GPS samples. |
| `status` | Recommended; invalid GPS fixes should be marked invalid. |

The `/imu` topic here is the **vehicle/navigation IMU**, not the Ouster internal IMU. It is used for startup yaw initialization when GPS+IMU auto-init is enabled.

## Timing Requirements

All required sensor topics must use a consistent time base.

| Requirement | Reason |
|---|---|
| `/ouster/points.header.stamp` must be monotonic. | FAST-LIO assumes forward time progression. |
| `/ouster/imu.header.stamp` must be monotonic. | IMU propagation depends on ordered samples. |
| `/ouster/points` and `/ouster/imu` must be time-synchronized. | Scan undistortion requires matching LiDAR and IMU time. |
| Per-point `t` must be consistent with the point-cloud timestamp. | FAST-LIO uses it for motion compensation. |
| Large message gaps should be avoided. | Long gaps can cause tracking loss or odometry jumps. |

Current Ouster configuration assumes:

| Parameter | Expected value |
|---|---|
| LiDAR model | Ouster 64 or compatible 64-line rotating LiDAR. |
| Scan lines | `64` |
| Point time unit | nanoseconds |
| LiDAR topic | `/ouster/points` |
| LiDAR IMU topic | `/ouster/imu` |

## Map Requirements

Map-based relocalization requires a prebuilt PCD map.

| Requirement | Description |
|---|---|
| Format | PCD point cloud. |
| Frame | `map`, preferably ENU if GPS output is required. |
| Coordinate consistency | The map must match the FAST-LIO local frame after the stored georeference transform. |
| Density | A downsampled map around `0.5 m` voxel size is preferred for online localization. |
| Metadata | Georeferenced maps should be kept with a YAML file containing GPS origin latitude/longitude and the transform from FAST-LIO `camera_init` to ENU/map. |

Recommended map artifacts:

| Artifact | Purpose |
|---|---|
| Raw georeferenced PCD | Archive/debug source map. |
| `0.5 m` downsampled PCD | Default online relocalization map. |
| Georeference YAML | Stores GPS origin and map transform metadata. |

Voxel downsampling does not change the map frame or GPS origin. A downsampled map can reuse the same georeference YAML as the raw map.

## Internally Produced Topics

The simulator or data provider does not need to publish these topics. They are produced by the FAST-LIO and relocalization stack.

### FAST-LIO Outputs

| Topic | Type | Meaning |
|---|---|---|
| `/perception/slam/fastlio/odometry` | `nav_msgs/msg/Odometry` | FAST-LIO local odometry, `camera_init -> body`. |
| `/perception/slam/fastlio/cloud_registered` | `sensor_msgs/msg/PointCloud2` | Current registered scan in the FAST-LIO local frame. |
| `/perception/slam/fastlio/cloud_registered_body` | `sensor_msgs/msg/PointCloud2` | Current scan in body frame, if enabled. |
| `/perception/slam/fastlio/raw` | `perception_msgs/msg/SLAM` | Raw FAST-LIO vehicle state used internally by relocalization mode. |

### Relocalization Outputs

| Topic | Type | Meaning |
|---|---|---|
| `/perception/slam/map_to_odom` | `nav_msgs/msg/Odometry` | Estimated `map -> camera_init` correction. Fitness is stored in `pose.covariance[0]`. |
| `/perception/slam/relocalized_odometry` | `nav_msgs/msg/Odometry` | FAST-LIO odometry corrected into the map frame. |
| `/perception/slam/relocalization/status` | `std_msgs/msg/String` | Human-readable NDT/GICP accept/reject status and fitness. |
| `/perception/slam/relocalization/submap` | `sensor_msgs/msg/PointCloud2` | Cropped local map region used by registration. |
| `/perception/slam/relocalization/scan_guess` | `sensor_msgs/msg/PointCloud2` | Current scan transformed by the initial registration guess. |
| `/perception/slam/relocalization/scan_aligned` | `sensor_msgs/msg/PointCloud2` | Current scan transformed by the final registration result. |
| `/perception/slam/relocalization/map` | `sensor_msgs/msg/PointCloud2` | Downsampled global map republished for visualization. |
| `/perception/slam` | `perception_msgs/msg/SLAM` | Final corrected SLAM output for downstream modules. |

## Relocalization Behavior

The relocalization node:

- loads a global PCD map,
- downsamples the map,
- crops a local submap around the current estimated vehicle pose,
- crops the current registered scan by range,
- aligns the scan to the local submap using NDT or GICP,
- accepts or rejects the correction based on fitness, translation jump, and yaw jump thresholds,
- publishes the accepted `map -> camera_init` correction.

Important default behavior:

| Setting | Current default |
|---|---:|
| Local map crop radius | `80 m` |
| Source scan max range | `80 m` |
| Map voxel size | `0.5 m` |
| Scan voxel size | `0.5 m` |
| NDT resolution | `2.0 m` |
| GICP max correspondence distance | `2.0 m` |

## Common Integration Failures

Avoid these when providing simulated or recorded data:

- Publishing a generic XYZ point cloud instead of an Ouster-style point cloud with `t` and `ring`.
- Missing per-point timestamps.
- LiDAR and IMU timestamps in different clocks.
- Non-monotonic timestamps.
- Long gaps in `/ouster/points` or `/ouster/imu`.
- GPS data that does not correspond to the map origin.
- Vehicle IMU yaw convention that is inconsistent with the configured yaw offset.
- A map generated from one LiDAR/IMU frame convention while runtime data uses a different convention.
