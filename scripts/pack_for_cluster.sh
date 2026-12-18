#!/usr/bin/env bash
# Pack the data the cluster needs into ONE archive, for clusters reachable only through JupyterHub
# (no SSH/rsync). Upload it with the JupyterLab file browser and unpack it in a JupyterHub terminal.
#
#   bash scripts/pack_for_cluster.sh [OUT.tar]        # default: ./cluster_data.tar (git-ignored)
#
# The archive has the layout data_root expects:
#   prepared/caravan5_filterseq180_h7/{dynamic.parquet,static.parquet,coverage_filter.csv,prepare_meta.json,samples/}
#   input_data_uba/{dynamic_forcings.csv,attributes.csv}
#   SHA256SUMS
# On the cluster (JupyterHub terminal):
#   mkdir -p ~/data && tar -xf ~/cluster_data.tar -C ~/data && (cd ~/data && sha256sum -c SHA256SUMS)
# then paths.data_root: ~/data in config/settings.yaml.
# Parquet is already compressed, so the tar is not compressed again (~215 MB).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="$(realpath -m "${1:-cluster_data.tar}")"

read -r PREPARED UBA < <(uv run --quiet python -c "
from lstm_transfer_cluster_test.settings import load_settings
from lstm_transfer_cluster_test.prepare import default_prepared_dir
s = load_settings(); print(default_prepared_dir(s.prepared_root), s.uba_dir)")

[[ -f "$PREPARED/dynamic.parquet" ]] || { echo "no prepared data in $PREPARED - run scripts/prepare.py first" >&2; exit 1; }
[[ -f "$UBA/dynamic_forcings.csv" && -f "$UBA/attributes.csv" ]] || { echo "UBA CSVs not found in $UBA" >&2; exit 1; }

STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/prepared" "$STAGE/input_data_uba"
# symlinks, no copies; tar -h stores the real files
ln -s "$PREPARED" "$STAGE/prepared/$(basename "$PREPARED")"
ln -s "$UBA/dynamic_forcings.csv" "$UBA/attributes.csv" "$STAGE/input_data_uba/"
(cd "$STAGE" && find -L prepared input_data_uba -type f | sort | xargs sha256sum > SHA256SUMS)
tar -chf "$OUT" -C "$STAGE" SHA256SUMS prepared input_data_uba
echo "archive: $OUT ($(du -h "$OUT" | cut -f1))"
tar -tf "$OUT" | sed 's/^/  /'
cat <<MSG

Next:
  1. JupyterLab -> file browser -> Upload (arrow icon) -> $(basename "$OUT")   (lands in your home directory)
  2. JupyterHub terminal:
       mkdir -p ~/data && tar -xf ~/$(basename "$OUT") -C ~/data && (cd ~/data && sha256sum -c SHA256SUMS) && rm ~/$(basename "$OUT")
  3. config/settings.yaml on the cluster:  paths.data_root: ~/data
MSG
