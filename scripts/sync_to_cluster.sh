#!/usr/bin/env bash
# Copy the prepared pretraining data (Parquet + JSON) and the UBA input CSVs to the cluster.
#
#   bash scripts/sync_to_cluster.sh user@cluster.example.org:/path/to/data [--dry-run]
#   CLUSTER_DEST=user@cluster:/path/to/data bash scripts/sync_to_cluster.sh
#
# Result on the cluster (set paths.data_root there to /path/to/data):
#   /path/to/data/prepared/caravan5_filterseq180_h7/{dynamic.parquet,static.parquet,coverage_filter.csv,prepare_meta.json,samples/}
#   /path/to/data/input_data_uba/{dynamic_forcings.csv,attributes.csv}
# Local source paths come from config/settings.yaml (+ env overrides), like everywhere else.
# rsync resumes interrupted transfers (--partial) and only sends what changed.
set -euo pipefail

DEST="${CLUSTER_DEST:-}"
DRY=""
for arg in "$@"; do
  case "$arg" in
    --dry-run|-n) DRY="--dry-run" ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) DEST="$arg" ;;
  esac
done
if [[ -z "$DEST" ]]; then
  echo "usage: $0 user@host:/remote/data_root [--dry-run]   (or set CLUSTER_DEST)" >&2
  exit 2
fi
DEST="${DEST%/}"

cd "$(dirname "$0")/.."
read -r PREPARED UBA < <(uv run --quiet python -c "
from lstm_transfer_cluster_test.settings import load_settings
from lstm_transfer_cluster_test.prepare import default_prepared_dir
s = load_settings(); print(default_prepared_dir(s.prepared_root), s.uba_dir)")

[[ -f "$PREPARED/dynamic.parquet" ]] || { echo "no prepared data in $PREPARED - run scripts/prepare.py first" >&2; exit 1; }
[[ -f "$UBA/dynamic_forcings.csv" && -f "$UBA/attributes.csv" ]] || { echo "UBA CSVs not found in $UBA" >&2; exit 1; }

RSYNC=(rsync -ah --partial --info=progress2,stats1 $DRY)
case "$DEST" in *:*) REMOTE_HOST="${DEST%%:*}"; REMOTE_PATH="${DEST#*:}"; ssh "$REMOTE_HOST" "mkdir -p '$REMOTE_PATH/prepared' '$REMOTE_PATH/input_data_uba'" ;;
                *) mkdir -p "$DEST/prepared" "$DEST/input_data_uba" ;; esac

echo ">> $PREPARED  ->  $DEST/prepared/"
"${RSYNC[@]}" "$PREPARED" "$DEST/prepared/"
echo ">> $UBA/  ->  $DEST/input_data_uba/"
"${RSYNC[@]}" "$UBA/dynamic_forcings.csv" "$UBA/attributes.csv" "$DEST/input_data_uba/"
echo "done. On the cluster set paths.data_root: ${DEST#*:} in config/settings.yaml (or DATA_ROOT)."
