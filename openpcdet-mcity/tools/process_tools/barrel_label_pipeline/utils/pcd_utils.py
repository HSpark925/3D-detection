import numpy as np
from pathlib import Path

_PCD_DTYPE = np.dtype([
    ('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('intensity', 'f4'),
    ('t', 'u4'), ('reflectivity', 'u2'), ('ring', 'u2'),
    ('ambient', 'u2'), ('range', 'u4'),
])


def read_pcd(path: Path) -> np.ndarray:
    """Read Ouster binary PCD → (N,3) float32 [x,y,z]."""
    with open(path, 'rb') as f:
        header = {}
        while True:
            line = f.readline().decode('utf-8', errors='ignore').strip()
            if line.startswith('DATA'):
                break
            if line and not line.startswith('#'):
                k, *v = line.split()
                header[k] = v
        data = f.read()

    n_pts = int(header['POINTS'][0])
    pts = np.frombuffer(data[:n_pts * _PCD_DTYPE.itemsize], dtype=_PCD_DTYPE)
    valid = np.isfinite(pts['x']) & np.isfinite(pts['y']) & np.isfinite(pts['z'])
    pts = pts[valid]
    return np.stack([pts['x'], pts['y'], pts['z']], axis=1).astype(np.float32)


def read_bin(path: Path) -> np.ndarray:
    """Read KITTI-format .bin → (N,3) float32 [x,y,z]."""
    pts = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    return pts[:, :3]
