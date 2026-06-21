#!/usr/bin/env python3
"""
Convert CARLA LiDAR .bin files (float32 Nx4: x,y,z,intensity) to .vtp
so ParaView can open them natively as point clouds.

Usage
-----
  # convert one file
  pvpython tools/process_tools/bin2vtp.py output/test_mcity_teleport/velodyne/front_10m_f00.bin

  # convert all .bin in a folder
  pvpython tools/process_tools/bin2vtp.py output/test_mcity_teleport/velodyne/

  # convert and save to a specific output dir
  pvpython tools/process_tools/bin2vtp.py output/test_mcity_teleport/velodyne/ --out_dir output/vtp

Output
------
  Each .bin → same-name .vtp next to the .bin (or in --out_dir).
  Open the .vtp files in ParaView normally (File → Open).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

try:
    from paraview.vtk.vtkCommonCore import vtkFloatArray, vtkPoints
    from paraview.vtk.vtkCommonDataModel import vtkPolyData, vtkCellArray
    from paraview.vtk.vtkIOXML import vtkXMLPolyDataWriter
except ImportError:
    from vtkmodules.vtkCommonCore import vtkFloatArray, vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkPolyData, vtkCellArray
    from vtkmodules.vtkIOXML import vtkXMLPolyDataWriter


def bin_to_vtp(bin_path: Path, vtp_path: Path):
    pts = np.fromfile(str(bin_path), dtype="float32").reshape(-1, 4)
    n = pts.shape[0]

    # VTK points
    vtk_pts = vtkPoints()
    vtk_pts.SetNumberOfPoints(n)
    for i, (x, y, z, _) in enumerate(pts):
        vtk_pts.SetPoint(i, float(x), float(y), float(z))

    # Intensity scalar
    intensity = vtkFloatArray()
    intensity.SetName("intensity")
    intensity.SetNumberOfComponents(1)
    intensity.SetNumberOfTuples(n)
    for i, row in enumerate(pts):
        intensity.SetValue(i, float(row[3]))

    # Range scalar (useful for coloring)
    rng = vtkFloatArray()
    rng.SetName("range_m")
    rng.SetNumberOfComponents(1)
    rng.SetNumberOfTuples(n)
    for i, (x, y, z, _) in enumerate(pts):
        rng.SetValue(i, float((x**2 + y**2 + z**2) ** 0.5))

    # Vertices (so ParaView renders dots, not empty topology)
    verts = vtkCellArray()
    for i in range(n):
        verts.InsertNextCell(1)
        verts.InsertCellPoint(i)

    pd = vtkPolyData()
    pd.SetPoints(vtk_pts)
    pd.SetVerts(verts)
    pd.GetPointData().AddArray(intensity)
    pd.GetPointData().AddArray(rng)
    pd.GetPointData().SetActiveScalars("intensity")

    writer = vtkXMLPolyDataWriter()
    writer.SetFileName(str(vtp_path))
    writer.SetInputData(pd)
    writer.Write()

    print(f"  {bin_path.name} → {vtp_path.name}  ({n} pts)")


def main():
    ap = argparse.ArgumentParser(description="Convert CARLA .bin → ParaView .vtp")
    ap.add_argument("input", help=".bin file or folder containing .bin files")
    ap.add_argument("--out_dir", default=None,
                    help="Output directory for .vtp files (default: same as input)")
    args = ap.parse_args()

    src = Path(args.input)
    if src.is_dir():
        bins = sorted(src.glob("*.bin"))
        if not bins:
            sys.exit(f"No .bin files found in {src}")
    elif src.is_file() and src.suffix == ".bin":
        bins = [src]
    else:
        sys.exit(f"Input must be a .bin file or a directory: {src}")

    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Converting {len(bins)} file(s)...")
    for b in bins:
        dest = (out_dir or b.parent) / (b.stem + ".vtp")
        bin_to_vtp(b, dest)
    print(f"Done. Open .vtp files in ParaView.")


if __name__ == "__main__":
    main()
