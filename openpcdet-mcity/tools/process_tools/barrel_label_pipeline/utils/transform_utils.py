import numpy as np


def quat_to_R(qx, qy, qz, qw) -> np.ndarray:
    """Quaternion (xyzw) → 3×3 rotation matrix."""
    return np.array([
        [1-2*(qy**2+qz**2),   2*(qx*qy-qz*qw),   2*(qx*qz+qy*qw)],
        [  2*(qx*qy+qz*qw), 1-2*(qx**2+qz**2),   2*(qy*qz-qx*qw)],
        [  2*(qx*qz-qy*qw),   2*(qy*qz+qx*qw), 1-2*(qx**2+qy**2)],
    ])


def pose_to_T(tx, ty, tz, qx, qy, qz, qw) -> np.ndarray:
    """Pose → 4×4 T_lidar_to_global (sensor position/orientation in world)."""
    T = np.eye(4)
    T[:3, :3] = quat_to_R(qx, qy, qz, qw)
    T[:3, 3] = [tx, ty, tz]
    return T


def load_poses(poses_file: str) -> dict:
    """
    Load poses.txt → dict {frame_id: T_lidar_to_global (4×4)}.
    Format: frame_id tx ty tz qx qy qz qw
    """
    poses = {}
    with open(poses_file) as f:
        for line in f:
            p = line.strip().split()
            if not p or p[0].startswith('#'):
                continue
            fid = p[0]
            tx, ty, tz = float(p[1]), float(p[2]), float(p[3])
            qx, qy, qz, qw = float(p[4]), float(p[5]), float(p[6]), float(p[7])
            poses[fid] = pose_to_T(tx, ty, tz, qx, qy, qz, qw)
    return poses


def global_barrel_to_lidar_frame(
    barrel: dict,
    T_global_to_lidar: np.ndarray,
    z_offset: float = 0.0,
) -> dict:
    """
    Transform barrel center + yaw from global ENU frame to LiDAR frame.

    T_global_to_lidar = inv(T_lidar_to_global)
    T_global_to_lidar is trusted to handle all coordinate transforms including Z.

    z_offset: apply ONLY if 00_validate.py reports a consistent vertical bias.
              Default is 0.0 (no correction).
    """
    c_global = np.array([barrel["x"], barrel["y"], barrel["z"], 1.0])
    c_lidar = T_global_to_lidar @ c_global

    R = T_global_to_lidar[:3, :3]
    frame_yaw = np.arctan2(R[1, 0], R[0, 0])
    yaw_lidar = barrel.get("yaw", 0.0) - frame_yaw

    return {
        **barrel,
        "x": float(c_lidar[0]),
        "y": float(c_lidar[1]),
        "z": float(c_lidar[2]) + z_offset,  # 0.0 unless calibration triggered
        "yaw": float(yaw_lidar),
    }
