#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OPENPCDET_DIR="${OPENPCDET_DIR:-/users/PAS2119/integin1212/OpenPCDet_mcity_clean}"
DATASET_DIR="${DATASET_DIR:-$ROOT_DIR/dataset_mcity_anchor_v2}"
CUSTOM_DATA_DIR="${CUSTOM_DATA_DIR:-$OPENPCDET_DIR/data/custom_anchor_v2}"
BARREL_CSV="${BARREL_CSV:-$ROOT_DIR/data_collection/mcity_anchor_barrels_v2.csv}"
FRAMES="${FRAMES:-20000}"
SEED="${SEED:-44}"
MAP_NAME="${MAP_NAME:-McityMap_Main}"
CARLA_HOST="${CARLA_HOST:-localhost}"
CARLA_PORT="${CARLA_PORT:-2000}"
CARLA_TIMEOUT="${CARLA_TIMEOUT:-180}"
CARLA_WAIT_SECONDS="${CARLA_WAIT_SECONDS:-120}"
CARLA_EGG="${CARLA_EGG:-$ROOT_DIR/CARLA_0.9.12/PythonAPI/carla/dist/carla-0.9.12-py3.7-linux-x86_64.egg}"
CARLA_PYTHON="${CARLA_PYTHON:-/users/PAS2119/integin1212/miniconda3/envs/carla0912/bin/python}"
OPENPCDET_PYTHON="${OPENPCDET_PYTHON:-python}"
DATASET_CFG="${DATASET_CFG:-tools/cfgs/dataset_configs/mcity_custom_dataset_anchor_v2.yaml}"
EXTRA_COLLECT_ARGS="${EXTRA_COLLECT_ARGS:-}"

clean_collector_dataset() {
  if [[ "$DATASET_DIR" != "$ROOT_DIR"/* ]]; then
    echo "Refusing to clean DATASET_DIR outside ROOT_DIR: $DATASET_DIR" >&2
    exit 1
  fi
  mkdir -p "$DATASET_DIR"
  rm -rf "$DATASET_DIR/velodyne" "$DATASET_DIR/labels" "$DATASET_DIR/metadata.json"
}

clean_openpcdet_custom() {
  case "$CUSTOM_DATA_DIR" in
    "$OPENPCDET_DIR/data/custom_anchor_v2"*) ;;
    *)
      echo "Refusing to clean unexpected CUSTOM_DATA_DIR: $CUSTOM_DATA_DIR" >&2
      exit 1
      ;;
  esac
  mkdir -p "$CUSTOM_DATA_DIR"
  rm -rf \
    "$CUSTOM_DATA_DIR/points" \
    "$CUSTOM_DATA_DIR/labels" \
    "$CUSTOM_DATA_DIR/ImageSets" \
    "$CUSTOM_DATA_DIR/gt_database" \
    "$CUSTOM_DATA_DIR/custom_infos_train.pkl" \
    "$CUSTOM_DATA_DIR/custom_infos_val.pkl" \
    "$CUSTOM_DATA_DIR/custom_infos_test.pkl" \
    "$CUSTOM_DATA_DIR/custom_dbinfos_train.pkl" \
    "$CUSTOM_DATA_DIR/mcity_openpcdet_summary.json" \
    "$CUSTOM_DATA_DIR/source_metadata.json"
}

echo "== Anchor v2 collection/setup =="
echo "DATASET_DIR=$DATASET_DIR"
echo "CUSTOM_DATA_DIR=$CUSTOM_DATA_DIR"
echo "BARREL_CSV=$BARREL_CSV"
echo "FRAMES=$FRAMES"
echo "SEED=$SEED"
echo "CARLA_HOST=$CARLA_HOST"
echo "CARLA_PORT=$CARLA_PORT"
echo "CARLA_TIMEOUT=$CARLA_TIMEOUT"

if [[ "${RUN_COLLECTION:-1}" == "1" ]]; then
  if [[ ! -f "$CARLA_EGG" ]]; then
    echo "CARLA egg not found: $CARLA_EGG" >&2
    exit 1
  fi

  echo "== Checking CARLA simulator readiness =="
  if ! PYTHONPATH="$CARLA_EGG:${PYTHONPATH:-}" "$CARLA_PYTHON" "$ROOT_DIR/data_collection/check_carla_ready.py" \
    --host "$CARLA_HOST" \
    --port "$CARLA_PORT" \
    --timeout 10 \
    --wait-seconds "$CARLA_WAIT_SECONDS" \
    --map "$MAP_NAME"; then
    echo "" >&2
    echo "Start CARLA in another terminal, wait for the Mcity world window/server to finish loading, then rerun this script:" >&2
    echo "  cd \"$ROOT_DIR/CARLA_0.9.12\" && ./CarlaUE4.sh -carla-rpc-port=$CARLA_PORT" >&2
    echo "" >&2
    echo "If CARLA is running on a different host or port, set CARLA_HOST and CARLA_PORT." >&2
    exit 1
  fi

  if [[ "${CLEAN_DATASET:-1}" == "1" ]]; then
    clean_collector_dataset
  fi

  PYTHONPATH="$CARLA_EGG:${PYTHONPATH:-}" "$CARLA_PYTHON" "$ROOT_DIR/data_collection/collect_mcity_bbox_bin_20k.py" \
    --host "$CARLA_HOST" \
    --port "$CARLA_PORT" \
    --timeout "$CARLA_TIMEOUT" \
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

if [[ "${CLEAN_CUSTOM:-1}" == "1" ]]; then
  clean_openpcdet_custom
fi

"$OPENPCDET_PYTHON" "$ROOT_DIR/data_collection/prepare_openpcdet_mcity.py" \
  --dataset "$DATASET_DIR" \
  --out "$CUSTOM_DATA_DIR" \
  --copy-metadata \
  --seed "$SEED"

(
  cd "$OPENPCDET_DIR"
  "$OPENPCDET_PYTHON" -m pcdet.datasets.custom.custom_dataset \
    create_custom_infos "$DATASET_CFG"
)

echo "== Setup complete. Training was not started. =="
