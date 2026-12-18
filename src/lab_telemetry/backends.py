"""Telemetry backends. Each gets a ``Snapshot`` and must raise on failure (the reporter catches,
warns and retries later - training is never interrupted by a backend).

* ``none``                    - nothing
* ``file``                    - JSON lines in <run_dir>/telemetry.jsonl
* ``prometheus_pushgateway``  - PUT to <url>/metrics/job/<job>/run_id/<run_id> (stdlib urllib)
* ``mlflow``                  - stub: logs metrics to MLflow if the ``mlflow`` package is installed
"""
from __future__ import annotations

import base64
import json
import os
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .exposition import render


@dataclass
class Snapshot:
    labels: dict
    status: str
    primary_metric_name: str
    values: dict
    event: str  # start | report | heartbeat | finish
    time: float
    error: str | None = None


class BackendUnavailable(RuntimeError):
    """The backend cannot work in this environment (e.g. package missing): disable it, do not retry."""


class Backend:
    name = "base"

    def push(self, snap: Snapshot):  # pragma: no cover - interface
        raise NotImplementedError

    def close(self, snap: Snapshot | None = None):
        pass


class NoneBackend(Backend):
    name = "none"

    def push(self, snap):
        pass


class FileBackend(Backend):
    """Appends one JSON object per push. Readable with ``pandas.read_json(path, lines=True)``."""
    name = "file"

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def push(self, snap):
        rec = {"time": datetime.fromtimestamp(snap.time, timezone.utc).isoformat(timespec="seconds"),
               "ts": round(snap.time, 3), "event": snap.event, "status": snap.status,
               "labels": snap.labels, "primary_metric_name": snap.primary_metric_name,
               "metrics": {k: v for k, v in snap.values.items() if v is not None}}
        if snap.error:
            rec["error"] = snap.error
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")


def _path_segment(name: str, value: str) -> str:
    """Grouping-key segment; base64 form when the value is empty or contains '/'."""
    value = str(value)
    if value == "" or "/" in value:
        enc = base64.urlsafe_b64encode(value.encode()).decode().rstrip("=") or "="
        return f"{name}@base64/{enc}"
    return f"{name}/" + urllib.parse.quote(value, safe="")


class PushgatewayBackend(Backend):
    """One Pushgateway group per run: job=<job>, run_id=<run_id>. PUT replaces the whole group, so a
    status change replaces the info series cleanly. Old groups are removed by ``lab_telemetry.cleanup``
    (or immediately with ``delete_on_finish``)."""
    name = "prometheus_pushgateway"

    def __init__(self, url, job="lab_training", timeout_sec=3.0, username=None, password=None,
                 delete_on_finish=False):
        if not url:
            raise BackendUnavailable("pushgateway url is not set (telemetry.pushgateway.url / LAB_TELEMETRY_PUSHGATEWAY_URL)")
        self.url = str(url).rstrip("/")
        self.job = job
        self.timeout = float(timeout_sec)
        self.delete_on_finish = bool(delete_on_finish)
        self.headers = {"Content-Type": "text/plain; version=0.0.4; charset=utf-8"}
        if username:
            tok = base64.b64encode(f"{username}:{password or ''}".encode()).decode()
            self.headers["Authorization"] = f"Basic {tok}"

    def group_url(self, run_id) -> str:
        return f"{self.url}/metrics/{_path_segment('job', self.job)}/{_path_segment('run_id', run_id)}"

    def _request(self, method, url, body: bytes | None = None):
        req = urllib.request.Request(url, data=body, method=method, headers=self.headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            if r.status >= 300:
                raise RuntimeError(f"pushgateway HTTP {r.status}")

    def push(self, snap):
        labels = {k: v for k, v in snap.labels.items() if k not in ("job",)}
        body = render(labels, snap.status, snap.primary_metric_name, snap.values).encode()
        self._request("PUT", self.group_url(snap.labels["run_id"]), body)

    def close(self, snap=None):
        if self.delete_on_finish and snap is not None:
            self._request("DELETE", self.group_url(snap.labels["run_id"]))


class MlflowBackend(Backend):
    """Stub: mirrors the metrics into an MLflow run (tags = labels). Needs ``pip install mlflow``."""
    name = "mlflow"

    def __init__(self, tracking_uri=None, experiment="lab-training"):
        try:
            import mlflow  # noqa: F401
            from mlflow.tracking import MlflowClient
        except ImportError as e:
            raise BackendUnavailable("mlflow is not installed (pip install mlflow)") from e
        uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI")
        self.client = MlflowClient(tracking_uri=uri)
        exp = self.client.get_experiment_by_name(experiment)
        self.exp_id = exp.experiment_id if exp else self.client.create_experiment(experiment)
        self.run = None

    def push(self, snap):
        if self.run is None:
            self.run = self.client.create_run(self.exp_id, run_name=snap.labels.get("run_id"),
                                              tags={f"lab.{k}": str(v) for k, v in snap.labels.items()})
        step = int(snap.values.get("global_step") or 0)
        ms = int(snap.time * 1000)
        from mlflow.entities import Metric
        metrics = [Metric(k, float(v), ms, step) for k, v in snap.values.items()
                   if isinstance(v, (int, float)) and v == v]
        if metrics:
            self.client.log_batch(self.run.info.run_id, metrics=metrics)

    def close(self, snap=None):
        if self.run is not None and snap is not None:
            self.client.set_terminated(self.run.info.run_id, "FINISHED" if snap.status == "finished" else "FAILED")


def make_backend(name: str, cfg: dict, run_dir=None, run_id: str = "run") -> Backend:
    name = (name or "none").strip().lower()
    if name in ("none", ""):
        return NoneBackend()
    if name == "file":
        fcfg = cfg.get("file") or {}
        path = fcfg.get("path")
        if not path:
            base = Path(run_dir) if run_dir else Path(os.path.expanduser("~/.lab_telemetry"))
            path = base / ("telemetry.jsonl" if run_dir else f"{run_id}.jsonl")
        return FileBackend(path)
    if name in ("prometheus_pushgateway", "pushgateway", "prometheus"):
        p = cfg.get("pushgateway") or {}
        return PushgatewayBackend(p.get("url"), p.get("job", "lab_training"), p.get("timeout_sec", 3),
                                  p.get("username"), p.get("password"), p.get("delete_on_finish", False))
    if name == "mlflow":
        m = cfg.get("mlflow") or {}
        return MlflowBackend(m.get("tracking_uri"), m.get("experiment", "lab-training"))
    raise ValueError(f"unknown telemetry backend {name!r} (none, file, prometheus_pushgateway, mlflow)")
