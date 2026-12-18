#!/usr/bin/env bash
# Whole pipeline in smoke mode, on the real prepared data and the real UBA CSVs (minutes, not hours):
#   1 prepare (skipped if up to date) -> 2 pretrain --smoke -> 3 kill -9 during training + --resume
#   -> 4 finetune --smoke -> 5 notebooks 01..04 via papermill (SMOKE_TEST=True) -> 6 telemetry check -> 7 pytest
#
#   bash scripts/smoke_all.sh            # from the repo root, after `uv sync`
# Executed notebooks go to runs/_executed/ (the notebooks in notebooks/ stay without outputs).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python            # not `uv run`: kill -9 must hit the Python process itself
[[ -x $PY ]] || { echo "run 'uv sync' first"; exit 1; }
KERNEL=${KERNEL:-lstm-transfer}
t0=$(date +%s)
step() { echo; echo "=== [$(( $(date +%s) - t0 ))s] $*"; }

step "1/7 prepare (cached)"
$PY scripts/prepare.py | tail -n 25

step "2/7 pretrain --smoke"
$PY scripts/pretrain.py --smoke 2>&1 | tr '\r' '\n' | grep -E "RUN|epoch +[0-9]+ \||NSE|telemetry:" || true

step "3/7 kill -9 during training, then --resume (separate RUNS_ROOT)"
TMP_RUNS=$(mktemp -d)
trap 'rm -rf "$TMP_RUNS"' EXIT
ARGS="--smoke --epochs 3 --max-steps-per-epoch 150 --no-eval"
RUNS_ROOT=$TMP_RUNS $PY scripts/pretrain.py $ARGS > "$TMP_RUNS/killed.log" 2>&1 &
PID=$!
CK=""
for _ in $(seq 1 1800); do
  CK=$(find "$TMP_RUNS" -name checkpoint_last.pt 2>/dev/null | head -n1)
  [[ -n "$CK" ]] && break
  kill -0 $PID 2>/dev/null || { echo "pretrain exited before the first checkpoint"; cat "$TMP_RUNS/killed.log"; exit 1; }
  sleep 0.1
done
kill -9 $PID; wait $PID 2>/dev/null || true
RD=$(dirname "$CK")
echo "killed after $(( $(wc -l < "$RD/history.csv") - 1 )) epoch(s): $RD"
RUNS_ROOT=$TMP_RUNS $PY scripts/pretrain.py $ARGS --resume 2>&1 | tr '\r' '\n' | grep -E "RESUME|resumed|epoch +[0-9]+ \|" || true
$PY - "$RD" <<'PYEOF'
import json, sys
from pathlib import Path
rd = Path(sys.argv[1])
hist = json.loads((rd / "history.json").read_text())
tel = [json.loads(l) for l in (rd / "telemetry.jsonl").read_text().splitlines()]
st = json.loads((rd / "status.json").read_text())["status"]
assert [r["epoch"] for r in hist] == [1, 2, 3], hist
assert len({t["labels"]["run_id"] for t in tel}) == 1 and tel[-1]["status"] == "finished"
assert st == "trained", st
print("resume OK: epochs 1,2,3 in one run dir, one telemetry run_id, status", st)
PYEOF

step "4/7 finetune --smoke (real UBA CSVs)"
$PY scripts/finetune.py --smoke 2>&1 | tr '\r' '\n' | grep -E "FT RUN|epoch +[0-9]+ \||NSE|ОШИБ|telemetry:" || true

step "5/7 notebooks 01..04 (papermill, SMOKE_TEST=True, kernel $KERNEL)"
mkdir -p runs/_executed
for nb in 01_prepare_data 02_pretrain 03_finetune 04_compare; do
  $PY -m papermill -k "$KERNEL" --log-level WARNING "notebooks/$nb.ipynb" "runs/_executed/$nb.ipynb" > /dev/null 2>&1 \
    && echo "  $nb: OK" || { echo "  $nb: FAILED (see runs/_executed/$nb.ipynb)"; exit 1; }
done

step "6/7 telemetry files of the latest smoke runs"
$PY - <<'PYEOF'
import json
from lstm_transfer_cluster_test.settings import load_settings
s = load_settings()
for stage in ("pretrain", "finetune"):
    runs = sorted((s.runs_root / "smoke" / stage).glob("*/*/n*/seed*/seq*/telemetry.jsonl"), key=lambda p: p.stat().st_mtime)
    assert runs, f"no telemetry.jsonl for {stage}"
    last = [json.loads(l) for l in runs[-1].read_text().splitlines()][-1]
    assert last["status"] == "finished", last
    print(f"  {stage}: {runs[-1].parent.name}  status={last['status']}  run_id={last['labels']['run_id']}  "
          f"epoch={last['metrics'].get('epoch')}  nse={last['metrics'].get('primary_metric', float('nan')):.3f}")
PYEOF

step "7/7 pytest"
$PY -m pytest -q 2>&1 | tail -n 3

step "smoke_all: everything passed"
