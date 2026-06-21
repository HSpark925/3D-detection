"""
Production-quality scoring for barrel label projection.

Scoring components:
  1. occupancy_ratio  — range-normalized point density (primary)
  2. vertical_coverage — points across z-slices (barrel shape check)
  3. center_proximity — nearest point to predicted center
  4. occlusion_state  — VISIBLE / OCCLUDED / OUTSIDE_FOV
"""
import numpy as np
from dataclasses import dataclass
from typing import Literal


OcclusionState = Literal["VISIBLE", "OCCLUDED", "OUTSIDE_FOV"]

RANGE_BINS = [
    # (max_range, min_pts, min_occupancy, score_scale)
    (10.0,  15, 0.40, 1.00),
    (20.0,   8, 0.25, 0.90),
    (35.0,   4, 0.15, 0.80),
    (50.0,   2, 0.08, 0.65),
]
MAX_RANGE = 50.0


@dataclass
class BarrelScore:
    composite:        float        # final weighted score [0, 1]
    occupancy_ratio:  float
    vertical_coverage: float
    center_proximity: float
    occlusion:        OcclusionState
    n_pts_in_box:     int
    range_m:          float
    keep:             bool
    reason:           str


def _range_thresholds(range_m: float):
    for max_r, min_pts, min_occ, scale in RANGE_BINS:
        if range_m <= max_r:
            return min_pts, min_occ, scale
    return None, None, None  # beyond max range


def _expected_points(range_m: float) -> float:
    """
    Expected points hitting a 0.8×0.8×1.2m barrel at given range.
    Based on Ouster OS1-128 at 10Hz: ~65k pts/scan.
    Angular resolution ~0.35° → point spacing ≈ range * 0.006 rad
    """
    if range_m < 1e-3:
        return 1.0
    angular_res = 0.35 * np.pi / 180.0          # radians per beam
    pt_spacing = range_m * angular_res           # meters between adjacent points
    barrel_cross_section = 0.8 * 1.2             # w × h
    return max(1.0, barrel_cross_section / (pt_spacing ** 2))


def _points_in_box(points: np.ndarray, cx, cy, cz, l, w, h, yaw) -> np.ndarray:
    """Boolean mask for points inside oriented 3D box."""
    cos_y = np.cos(-yaw)
    sin_y = np.sin(-yaw)
    dx = points[:, 0] - cx
    dy = points[:, 1] - cy
    dz = points[:, 2] - cz
    px =  cos_y * dx + sin_y * dy
    py = -sin_y * dx + cos_y * dy
    return (np.abs(px) <= l / 2) & (np.abs(py) <= w / 2) & (np.abs(dz) <= h / 2)


def _vertical_coverage(points_in_box: np.ndarray, barrel: dict, n_slices: int = 5) -> float:
    """
    Fraction of z-slices that contain at least one point.
    Real barrel: points from bottom to top → coverage > 0.4.
    Wall/ground artifact: points concentrated in 1-2 slices → coverage < 0.3.
    """
    if len(points_in_box) == 0:
        return 0.0
    z_vals = points_in_box[:, 2]
    z_min = barrel["z"] - barrel["h"] / 2
    z_max = barrel["z"] + barrel["h"] / 2
    edges = np.linspace(z_min, z_max, n_slices + 1)
    occupied = sum(
        1 for i in range(n_slices)
        if np.any((z_vals >= edges[i]) & (z_vals < edges[i + 1]))
    )
    return occupied / n_slices


def _center_proximity(points: np.ndarray, barrel: dict, sigma: float = 0.4) -> float:
    """Gaussian proximity of nearest point to barrel center."""
    d = np.linalg.norm(
        points[:, :3] - np.array([barrel["x"], barrel["y"], barrel["z"]]),
        axis=1,
    )
    return float(np.exp(-d.min() / sigma)) if len(d) > 0 else 0.0


def _occlusion_state(
    points: np.ndarray,
    barrel: dict,
    occlusion_radius: float = 0.25,
) -> OcclusionState:
    """
    Raycast from LiDAR origin (0,0,0) to barrel center.
    If a point blocks the ray before reaching the barrel, it's OCCLUDED.
    """
    bc = np.array([barrel["x"], barrel["y"], barrel["z"]])
    dist = np.linalg.norm(bc)
    if dist < 1e-3:
        return "VISIBLE"

    ray_dir = bc / dist

    # project all points onto ray
    proj = points[:, :3] @ ray_dir              # scalar projection
    # perpendicular distance to ray
    perp = np.linalg.norm(
        points[:, :3] - np.outer(proj, ray_dir), axis=1
    )

    # blockers: closer than barrel, near the ray line
    blockers = (proj < dist - 0.3) & (proj > 0.5) & (perp < occlusion_radius)
    if blockers.any():
        return "OCCLUDED"
    return "VISIBLE"


def score_barrel(points: np.ndarray, barrel: dict) -> BarrelScore:
    """
    Full production scoring for one barrel in one LiDAR frame.

    Parameters
    ----------
    points  : (N, 3+) float32 array in LiDAR frame
    barrel  : dict with keys x, y, z, l, w, h, yaw
    """
    range_m = np.sqrt(barrel["x"] ** 2 + barrel["y"] ** 2)

    # --- range gate ---
    if range_m > MAX_RANGE:
        return BarrelScore(0., 0., 0., 0., "OUTSIDE_FOV", 0, range_m,
                           False, "beyond_max_range")

    min_pts, min_occ, scale = _range_thresholds(range_m)

    # --- points in box ---
    mask = _points_in_box(
        points,
        barrel["x"], barrel["y"], barrel["z"],
        barrel["l"], barrel["w"], barrel["h"], barrel["yaw"],
    )
    n_pts = int(mask.sum())
    pts_in = points[mask]

    # --- occupancy ratio ---
    expected = _expected_points(range_m)
    occ_ratio = min(n_pts / expected, 1.0)

    # --- vertical coverage ---
    v_cov = _vertical_coverage(pts_in, barrel)

    # --- center proximity ---
    prox = _center_proximity(points, barrel) if len(points) > 0 else 0.0

    # --- occlusion ---
    occ_state = _occlusion_state(points, barrel)

    # --- hard gates ---
    if n_pts < min_pts and occ_state == "VISIBLE":
        return BarrelScore(0., occ_ratio, v_cov, prox, occ_state, n_pts,
                           range_m, False, "too_few_points")

    if occ_ratio < min_occ and occ_state == "VISIBLE":
        return BarrelScore(0., occ_ratio, v_cov, prox, occ_state, n_pts,
                           range_m, False, "low_occupancy")

    # --- composite score ---
    # weights: occupancy 50%, vertical 30%, proximity 20%
    raw = 0.50 * occ_ratio + 0.30 * v_cov + 0.20 * prox
    composite = raw * scale

    # occluded barrel: reduce score but don't discard
    if occ_state == "OCCLUDED":
        composite *= 0.6

    keep = composite >= 0.25
    reason = "ok" if keep else "low_composite"

    return BarrelScore(
        composite=round(composite, 4),
        occupancy_ratio=round(occ_ratio, 4),
        vertical_coverage=round(v_cov, 4),
        center_proximity=round(prox, 4),
        occlusion=occ_state,
        n_pts_in_box=n_pts,
        range_m=round(range_m, 2),
        keep=keep,
        reason=reason,
    )
