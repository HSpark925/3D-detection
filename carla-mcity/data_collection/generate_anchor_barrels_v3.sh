#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# generate_anchor_barrels_v3.sh
#
# Generates traffic-barrel CSV for the 4 MCity anchor-pair segments using
# 1 m spacing between each pair of anchor points.
#
# Anchor pairs (x, y only; z is snapped to road during data collection):
#   Pair 1 — North segment (58.441,15.570) → (44.862,11.645)   ~14 m / 15 barrels
#   Pair 2 — South curve   (96.111,-93.209)→ (100.127,-82.821) ~11 m / 12 barrels
#   Pair 3 — East short    (98.386,-46.268)→ (97.916,-40.537)   ~6 m /  6 barrels
#   Pair 4 — Long north    (140.575,-24.602)→(139.845,80.928)  ~106 m /106 barrels
#
# Total: ~139 barrels across all 4 segments.
#
# Usage (no CARLA needed; collector snaps z to road automatically):
#   bash data_collection/generate_anchor_barrels_v3.sh
#
# Optional — snap z to road via CARLA (CARLA server must be running):
#   SNAP_Z=1 MAP_NAME=McityMap_Main bash data_collection/generate_anchor_barrels_v3.sh
# ---------------------------------------------------------------------------
set -euo pipefail

cd "$(dirname "$0")/.."

OUT="${OUT:-data_collection/mcity_anchor_barrels_v3.csv}"
SPACING="${SPACING:-1.0}"
SNAP_Z="${SNAP_Z:-0}"           # set SNAP_Z=1 to query CARLA for road elevation
MAP_NAME="${MAP_NAME:-McityMap_Main}"

# z=0.0 is fine here; collect_mcity_bbox_bin_20k.py snaps to road by default
# via --snap-barrel-z-to-road (enabled by default in finalize_args).

CMD=(
  python3 data_collection/generate_anchor_barrel_wall_csv.py
  --out "$OUT"
  --spacing "$SPACING"
  --fill-segment
  --align-yaw-to-segment
  # -----------------------------------------------------------------------
  # Pair 1 — North approach segment
  #   Start: (58.441, 15.570)   End: (44.862, 11.645)   ~14 m → 15 barrels
  # -----------------------------------------------------------------------
  --anchor-pair '58.441,15.570,0.0,0.0:44.862,11.645,0.0,0.0'
  # -----------------------------------------------------------------------
  # Pair 2 — South curve segment
  #   Start: (96.111, -93.209)   End: (100.127, -82.821)  ~11 m → 12 barrels
  # -----------------------------------------------------------------------
  --anchor-pair '96.111,-93.209,0.0,0.0:100.127,-82.821,0.0,0.0'
  # -----------------------------------------------------------------------
  # Pair 3 — East short segment
  #   Start: (98.386, -46.268)   End: (97.916, -40.537)   ~6 m → 6 barrels
  # -----------------------------------------------------------------------
  --anchor-pair '98.386,-46.268,0.0,0.0:97.916,-40.537,0.0,0.0'
  # -----------------------------------------------------------------------
  # Pair 4 — Long north boundary
  #   Start: (140.575, -24.602)  End: (139.845, 80.928)  ~106 m → 106 barrels
  # -----------------------------------------------------------------------
  --anchor-pair '140.575,-24.602,0.0,0.0:139.845,80.928,0.0,0.0'
)

if [[ "$SNAP_Z" == "1" ]]; then
  echo "[generate_anchor_barrels_v3] Snapping z to road via CARLA (map=$MAP_NAME) ..."
  CMD+=(--snap-z-to-road --map "$MAP_NAME")
else
  echo "[generate_anchor_barrels_v3] Using z=0.0 (collector will snap to road at runtime)"
fi

"${CMD[@]}"
echo "[generate_anchor_barrels_v3] Done. Wrote barrel CSV: $OUT"
echo "  Pair 1 (north):  58.441,15.570 → 44.862,11.645   ~15 barrels"
echo "  Pair 2 (south):  96.111,-93.209 → 100.127,-82.821 ~12 barrels"
echo "  Pair 3 (east):   98.386,-46.268 → 97.916,-40.537  ~6 barrels"
echo "  Pair 4 (long N): 140.575,-24.602 → 139.845,80.928 ~106 barrels"
echo "  Total: ~139 barrels, 1 m spacing"
