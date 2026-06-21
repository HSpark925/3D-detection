#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OPENPCDET_DIR="${OPENPCDET_DIR:-/users/PAS2119/integin1212/OpenPCDet_mcity_clean}"
DATASET_DIR="${DATASET_DIR:-$ROOT_DIR/dataset_mcity_spawn}"
CUSTOM_DATA_DIR="${CUSTOM_DATA_DIR:-$OPENPCDET_DIR/data/custom}"
BARREL_CSV="${BARREL_CSV:-$ROOT_DIR/data_collection/mcity_anchor_barrels_v3.csv}"
FRAMES="${FRAMES:-20000}"
SEED="${SEED:-42}"
MAP_NAME="${MAP_NAME:-McityMap_Main}"
CARLA_EGG="${CARLA_EGG:-$ROOT_DIR/CARLA_0.9.12/PythonAPI/carla/dist/carla-0.9.12-py3.7-linux-x86_64.egg}"
CFG_FILE="${CFG_FILE:-tools/cfgs/custom_models/pointpillar_mcity.yaml}"
COLLECT_PYTHON="${COLLECT_PYTHON:-python3}"
TRAIN_PYTHON="${TRAIN_PYTHON:-python3}"
EXTRA_COLLECT_ARGS="${EXTRA_COLLECT_ARGS:-}"
EXTRA_TRAIN_ARGS="${EXTRA_TRAIN_ARGS:-}"

clean_collector_dataset() {
  if [[ "$DATASET_DIR" != "$ROOT_DIR"/* ]]; then
    echo "Refusing to clean DATASET_DIR outside ROOT_DIR: $DATASET_DIR" >&2
    exit 1
  fi
  mkdir -p "$DATASET_DIR"
  rm -rf "$DATASET_DIR/velodyne" "$DATASET_DIR/labels" "$DATASET_DIR/metadata.json"
}

clean_openpcdet_custom() {
  if [[ "$CUSTOM_DATA_DIR" != "$OPENPCDET_DIR/data/custom" ]]; then
    echo "Refusing to clean unexpected CUSTOM_DATA_DIR: $CUSTOM_DATA_DIR" >&2
    exit 1
  fi
  mkdir -p "$CUSTOM_DATA_DIR"
  rm -rf \
    "$CUSTOM_DATA_DIR/points" \
    "$CUSTOM_DATA_DIR/labels" \
    "$CUSTOM_DATA_DIR/ImageSets" \
    "$CUSTOM_DATA_DIR/gt_database" \
    "$CUSTOM_DATA_DIR/custom_infos_train.pkl" \
    "$CUSTOM_DATA_DIR/custom_infos_val.pkl" \
    "$CUSTOM_DATA_DIR/custom_dbinfos_train.pkl" \
    "$CUSTOM_DATA_DIR/mcity_openpcdet_summary.json" \
    "$CUSTOM_DATA_DIR/source_metadata.json"
}

echo "== Mcity data collection -> OpenPCDet training setup =="
echo "ROOT_DIR=$ROOT_DIR"
echo "OPENPCDET_DIR=$OPENPCDET_DIR"
echo "DATASET_DIR=$DATASET_DIR"
echo "CUSTOM_DATA_DIR=$CUSTOM_DATA_DIR"
echo "BARREL_CSV=$BARREL_CSV"
echo "FRAMES=$FRAMES"

if [[ "${REGENERATE_BARRELS:-0}" == "1" ]]; then
  echo "== Regenerating anchor barrel CSV =="
  OUT="$BARREL_CSV" MAP_NAME="$MAP_NAME" SPACING=1.0 COUNT=10 \
    bash "$ROOT_DIR/data_collection/generate_anchor_barrels.sh"
fi

if [[ "${RUN_COLLECTION:-1}" == "1" ]]; then
  echo "== Collecting CARLA LiDAR dataset =="
  if [[ "${CLEAN_DATASET:-1}" == "1" ]]; then
    clean_collector_dataset
  fi
  PYTHONPATH="$CARLA_EGG:${PYTHONPATH:-}" "$COLLECT_PYTHON" "$ROOT_DIR/data_collection/collect_mcity_bbox_bin_20k.py" \
    --map "$MAP_NAME" \
    --out "$DATASET_DIR" \
    --frames "$FRAMES" \
    --seed "$SEED" \
    --cars 10 \
    --pedestrians 10 \
    --barrels 0 \
    --barrel-csv "$BARREL_CSV" \
    --label-filters 'Car=vehicle.*;Pedestrian=walker.pedestrian.*;Barrel=static.prop.barrel' \
    $EXTRA_COLLECT_ARGS
fi

echo "== Converting collector output to OpenPCDet custom format =="
if [[ "${CLEAN_CUSTOM:-1}" == "1" ]]; then
  clean_openpcdet_custom
fi
"$TRAIN_PYTHON" "$ROOT_DIR/data_collection/prepare_openpcdet_mcity.py" \
  --dataset "$DATASET_DIR" \
  --out "$CUSTOM_DATA_DIR" \
  --copy-metadata \
  --seed "$SEED"

echo "== Building OpenPCDet custom infos/database =="
(
  cd "$OPENPCDET_DIR"
  "$TRAIN_PYTHON" -m pcdet.datasets.custom.custom_dataset \
    create_custom_infos tools/cfgs/dataset_configs/mcity_custom_dataset.yaml
)

if [[ "${RUN_TRAINING:-1}" == "1" ]]; then
  echo "== Starting OpenPCDet training =="
  (
    cd "$OPENPCDET_DIR/tools"
    "$TRAIN_PYTHON" train.py --cfg_file "$CFG_FILE" $EXTRA_TRAIN_ARGS
  )
else
  echo "RUN_TRAINING=0, training command skipped."
fi
