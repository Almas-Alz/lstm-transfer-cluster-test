"""Lab-wide metric schema and the Prometheus text exposition format (no prometheus_client needed).

Every metric carries the identity labels of the run (user, host, gpu_name, project, domain,
model_name, run_id, slurm_job_id + extra labels). The run status is NOT a label of every series -
a label change would split each loss curve into two series when a run finishes. Instead:
  lab_training_info{..., status="running|finished|failed", primary_metric_name="nse"} 1
  lab_training_status_code{...} 0|1|2      (running / finished / failed)
"""
from __future__ import annotations

import math
import re

PREFIX = "lab_training_"
STATUS_CODES = {"running": 0, "finished": 1, "failed": 2}

# name -> help text. These names are the contract with the Grafana dashboard (monitoring/).
METRICS = {
    "info": "Run metadata; value 1. Labels include status and primary_metric_name.",
    "status_code": "0 running, 1 finished, 2 failed",
    "epoch": "Current epoch (fractional inside an epoch)",
    "total_epochs": "Planned number of epochs",
    "global_step": "Optimizer steps so far",
    "total_steps": "Planned number of optimizer steps",
    "progress_ratio": "Progress 0..1 (epoch / total_epochs or step / total_steps)",
    "train_loss": "Training loss (running mean of the current epoch)",
    "val_loss": "Validation loss of the last finished epoch",
    "primary_metric": "Main quality metric; its name is the metric_name label (nse, accuracy, perplexity, ...)",
    "samples_per_second": "Training throughput",
    "eta_seconds": "Estimated time to the end of training",
    "gpu_memory_used_bytes": "GPU memory reserved by this process",
    "gpu_memory_total_bytes": "Total memory of the GPU in use",
    "start_time_seconds": "Unix time the run started",
    "heartbeat_timestamp_seconds": "Unix time of the last report() from the training loop (stale = hung run)",
    "end_time_seconds": "Unix time the run finished or failed",
}

_LABEL_RE = re.compile(r"[^a-zA-Z0-9_]")


def sanitize_name(name: str) -> str:
    s = _LABEL_RE.sub("_", str(name))
    return s if s and not s[0].isdigit() else "_" + s


def escape_label_value(v) -> str:
    return str(v).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _labels(d: dict) -> str:
    if not d:
        return ""
    return "{" + ",".join(f'{sanitize_name(k)}="{escape_label_value(v)}"' for k, v in d.items()) + "}"


def _fmt(v: float) -> str:
    if math.isnan(v):
        return "NaN"
    if math.isinf(v):
        return "+Inf" if v > 0 else "-Inf"
    return repr(float(v))


def render(labels: dict, status: str, primary_metric_name: str, values: dict) -> str:
    """Prometheus text format for one run. ``values``: metric short name -> number (None/NaN skipped)."""
    out = []

    def emit(name, value, extra=None, help_text=None):
        full = PREFIX + name
        out.append(f"# HELP {full} {help_text or METRICS.get(name, name)}")
        out.append(f"# TYPE {full} gauge")
        out.append(f"{full}{_labels({**labels, **(extra or {})})} {_fmt(value)}")

    emit("info", 1, {"status": status, "primary_metric_name": primary_metric_name})
    emit("status_code", STATUS_CODES.get(status, 2))
    for name, v in values.items():
        if v is None:
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if math.isnan(v):
            continue
        if name == "primary_metric":
            emit(name, v, {"metric_name": primary_metric_name})
        else:
            emit(sanitize_name(name), v)
    return "\n".join(out) + "\n"
