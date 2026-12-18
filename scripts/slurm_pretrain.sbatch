#!/bin/bash
# Example SLURM job for one full pretraining (+ fine-tuning) run, if the cluster has SLURM besides JupyterHub.
#   sbatch --export=ALL,N=300 scripts/slurm_pretrain.sbatch
#   for n in 100 300 500 1000; do sbatch --export=ALL,N=$n scripts/slurm_pretrain.sbatch; done
# Re-submitting the same job continues it from checkpoint_last.pt (--resume auto). Note: a finished
# run is not "unfinished", so re-submitting after success starts a second run. Adjust partition/GPU/time.
#SBATCH --job-name=lstm-pre
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
N=${N:-300}
SEED=${SEED:-42}
export LAB_TELEMETRY_BACKENDS=${LAB_TELEMETRY_BACKENDS:-file,prometheus_pushgateway}
# export LAB_TELEMETRY_PUSHGATEWAY_URL=http://pushgateway.lab.local:9091   # or telemetry.pushgateway.url in settings.yaml

PY=.venv/bin/python
$PY scripts/pretrain.py --n "$N" --seed "$SEED" --resume auto    # continue the unfinished run or start one
$PY scripts/finetune.py --n "$N" --pretrain-seed "$SEED"
