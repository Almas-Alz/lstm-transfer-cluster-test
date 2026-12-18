#!/usr/bin/env bash
# Download the prepared data from a GitHub release of this (private) repository and unpack it into
# DATA_ROOT (default ~/data). Meant for the cluster: needs only bash, curl, tar, python3, sha256sum.
#
#   export GITHUB_TOKEN=<token>          # fine-grained token, this repo only, Contents: Read-only
#   bash scripts/fetch_data_release.sh [TAG]          # default TAG: data-v1
#   DATA_ROOT=/scratch/$USER/data bash scripts/fetch_data_release.sh
#
# Then set paths.data_root in config/settings.yaml to the same directory.
set -euo pipefail
REPO=${REPO:-Almas-Alz/lstm-transfer-cluster-test}
TAG=${1:-data-v1}
ASSET=${ASSET:-cluster_data.tar}
DEST=${DATA_ROOT:-$HOME/data}
: "${GITHUB_TOKEN:?set GITHUB_TOKEN (fine-grained token with Contents: Read-only for $REPO)}"
AUTH=(-H "Authorization: Bearer $GITHUB_TOKEN" -H "X-GitHub-Api-Version: 2022-11-28")

echo ">> release $TAG of $REPO"
ID=$(curl -fsSL "${AUTH[@]}" "https://api.github.com/repos/$REPO/releases/tags/$TAG" |
     python3 -c "import json,sys; a=[x for x in json.load(sys.stdin)['assets'] if x['name']=='$ASSET']; print(a[0]['id'] if a else '')") ||
  { echo "cannot read the release (wrong token / no access / no tag $TAG)" >&2; exit 1; }
[[ -n "$ID" ]] || { echo "no asset $ASSET in release $TAG" >&2; exit 1; }

mkdir -p "$DEST"
TMP="$DEST/.$ASSET.part"
echo ">> downloading $ASSET -> $DEST"
curl -fL --retry 5 --retry-delay 5 -C - "${AUTH[@]}" -H "Accept: application/octet-stream" \
     -o "$TMP" "https://api.github.com/repos/$REPO/releases/assets/$ID"
echo ">> unpacking"
tar -xf "$TMP" -C "$DEST"
(cd "$DEST" && sha256sum -c --quiet SHA256SUMS) || { echo "checksum mismatch - archive kept at $TMP" >&2; exit 1; }
rm -f "$TMP"
echo ">> OK: all files match SHA256SUMS"
du -sh "$DEST/prepared"/* "$DEST/input_data_uba"
echo "set paths.data_root: $DEST in config/settings.yaml (or export DATA_ROOT=$DEST)"
