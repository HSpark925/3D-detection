#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

OUT="${OUT:-data_collection/mcity_anchor_barrels_preview.csv}" \
  MAP_NAME="${MAP_NAME:-McityMap_Main}" \
  SPACING="${SPACING:-1.0}" \
  COUNT="${COUNT:-10}" \
  bash data_collection/generate_anchor_barrels.sh

python3 data_collection/spawn_barrels_preview.py \
  --barrel-csv "$OUT" \
  --map="${MAP_NAME:-McityMap_Main}" \
  --progress-interval=1000
