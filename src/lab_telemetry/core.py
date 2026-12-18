"""TrainingReporter - the only class a training script needs.

    from lab_telemetry import TrainingReporter
    with TrainingReporter(project="my-project", domain="nlp", model_name="bert-base",
                          total_epochs=10, primary_metric="accuracy") as rep:
        for epoch in range(10):
            for step, batch in enumerate(loader):
                ...
                rep.report(epoch=epoch + step / len(loader), global_step=gs, train_loss=loss.item())
            rep.report(epoch=epoch + 1, val_loss=vl, metric=acc)
    # leaving the block: status "finished"; an exception (also Ctrl-C / notebook stop): "failed"

``report()`` only updates an in-memory snapshot (no I/O, no GPU sync). A daemon thread sends the
newest snapshot at most every ``min_interval_sec`` (default 10 s) to the configured backends.
A failing backend (server down, network) logs a warning and is retried later with backoff;
training never fails because of telemetry.
"""
from __future__ import annotations

import atexit
import copy
import getpass
import logging
import math
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from .backends import Backend, BackendUnavailable, Snapshot, make_backend

log = logging.getLogger("lab_telemetry")

DEFAULTS = {
    "backends": ["file"],
    "min_interval_sec": 10.0,
    "keepalive_sec": 60.0,
    "warn_every_sec": 300.0,
    "pushgateway": {"url": None, "job": "lab_training", "timeout_sec": 3.0, "username": None, "password": None,
                    "delete_on_finish": False},
    "mlflow": {"tracking_uri": None, "experiment": "lab-training"},
    "file": {"path": None},
}


# --------------------------------------------------------------------------- configuration
def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(config=None) -> dict:
    """Telemetry config from a dict, a YAML/JSON file (its ``telemetry:`` section if present) or None,
    then environment overrides:
    LAB_TELEMETRY_BACKENDS="file,prometheus_pushgateway", LAB_TELEMETRY_PUSHGATEWAY_URL,
    LAB_TELEMETRY_PUSHGATEWAY_USER / _PASSWORD, LAB_TELEMETRY_MIN_INTERVAL, LAB_TELEMETRY_PROJECT,
    LAB_TELEMETRY_DOMAIN, MLFLOW_TRACKING_URI."""
    cfg = copy.deepcopy(DEFAULTS)
    if isinstance(config, (str, os.PathLike)):
        p = Path(config).expanduser()
        text = p.read_text()
        if p.suffix in (".yaml", ".yml"):
            import yaml  # optional dependency, only for YAML files
            data = yaml.safe_load(text) or {}
        else:
            import json
            data = json.loads(text)
        config = data.get("telemetry", data)
    _deep_update(cfg, copy.deepcopy(config or {}))
    env = os.environ
    if env.get("LAB_TELEMETRY_BACKENDS"):
        cfg["backends"] = [b.strip() for b in env["LAB_TELEMETRY_BACKENDS"].split(",") if b.strip()]
    if env.get("LAB_TELEMETRY_PUSHGATEWAY_URL"):
        cfg["pushgateway"]["url"] = env["LAB_TELEMETRY_PUSHGATEWAY_URL"]
    if env.get("LAB_TELEMETRY_PUSHGATEWAY_USER"):
        cfg["pushgateway"]["username"] = env["LAB_TELEMETRY_PUSHGATEWAY_USER"]
    if env.get("LAB_TELEMETRY_PUSHGATEWAY_PASSWORD"):
        cfg["pushgateway"]["password"] = env["LAB_TELEMETRY_PUSHGATEWAY_PASSWORD"]
    if env.get("LAB_TELEMETRY_MIN_INTERVAL"):
        cfg["min_interval_sec"] = float(env["LAB_TELEMETRY_MIN_INTERVAL"])
    for k in ("project", "domain"):
        if env.get(f"LAB_TELEMETRY_{k.upper()}"):
            cfg[k] = env[f"LAB_TELEMETRY_{k.upper()}"]
    if env.get("MLFLOW_TRACKING_URI"):
        cfg["mlflow"]["tracking_uri"] = env["MLFLOW_TRACKING_URI"]
    if isinstance(cfg["backends"], str):
        cfg["backends"] = [b.strip() for b in cfg["backends"].split(",")]
    return cfg


# --------------------------------------------------------------------------- environment labels
def current_user() -> str:
    return os.environ.get("JUPYTERHUB_USER") or getpass.getuser()


def _torch():
    return sys.modules.get("torch")  # never import torch ourselves (JAX/TF users)


def gpu_name() -> str:
    t = _torch()
    try:
        if t is not None and t.cuda.is_available():
            return t.cuda.get_device_name(t.cuda.current_device())
    except Exception:
        pass
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=3).stdout.strip().splitlines()
        if out:
            vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
            idx = int(vis) if vis.isdigit() and int(vis) < len(out) else 0
            return out[idx].strip()
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return "cpu"


def gpu_memory() -> tuple[float | None, float | None]:
    t = _torch()
    try:
        if t is not None and t.cuda.is_available():
            dev = t.cuda.current_device()
            return float(t.cuda.memory_reserved(dev)), float(t.cuda.get_device_properties(dev).total_memory)
    except Exception:
        pass
    return None, None


def default_run_id(user: str, project: str) -> str:
    return f"{user}-{project}-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"


# --------------------------------------------------------------------------- reporter
class TrainingReporter:
    """See module docstring. All arguments except ``project``/``domain``/``model_name`` are optional.

    run_id         stable id of the run (re-use it when resuming, so the dashboard shows one run)
    total_epochs   for progress / ETA
    primary_metric name of the main quality metric passed as ``metric=`` (nse, accuracy, perplexity...)
    run_dir        where the ``file`` backend writes telemetry.jsonl
    config         dict or path to YAML/JSON (section ``telemetry``); env vars override it
    backends       list overriding config["backends"]
    extra_labels   additional constant labels, e.g. {"stage": "pretrain"}
    """

    def __init__(self, project: str, domain: str, model_name: str, run_id: str | None = None,
                 total_epochs: float | None = None, primary_metric: str = "metric", run_dir=None,
                 config=None, backends=None, extra_labels: dict | None = None,
                 min_interval_sec: float | None = None, total_steps: float | None = None):
        self.cfg = load_config(config)
        if backends is not None:
            self.cfg["backends"] = list(backends) if not isinstance(backends, str) else [backends]
        if min_interval_sec is not None:
            self.cfg["min_interval_sec"] = float(min_interval_sec)
        user = current_user()
        self.run_id = run_id or default_run_id(user, project)
        self.labels = {"user": user, "host": socket.gethostname(), "gpu_name": gpu_name(),
                       "project": project, "domain": domain, "model_name": model_name,
                       "run_id": self.run_id, "slurm_job_id": os.environ.get("SLURM_JOB_ID", "")}
        for k, v in (extra_labels or {}).items():
            self.labels.setdefault(str(k), str(v))
        self.primary_metric = primary_metric
        self.run_dir = run_dir
        self.status = "running"
        self.error: str | None = None
        self._values: dict = {"total_epochs": total_epochs, "total_steps": total_steps}
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._dirty = False
        self._thread: threading.Thread | None = None
        self._started = False
        self._finished = False
        self._backends: list[Backend] = []
        self._fail: dict[str, dict] = {}
        self._t_start = None
        self._last_push = 0.0
        self._prog0 = None  # progress at the first report (resumed runs): ETA counts only this session

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> "TrainingReporter":
        if self._started:
            return self
        self._started = True
        self._t_start = time.time()
        with self._lock:
            self._values["start_time_seconds"] = self._t_start
            self._values["heartbeat_timestamp_seconds"] = self._t_start
        for name in self.cfg.get("backends") or []:
            try:
                b = make_backend(name, self.cfg, self.run_dir, self.run_id)
                if b.name != "none":
                    self._backends.append(b)
            except BackendUnavailable as e:
                log.warning("telemetry backend %s disabled: %s", name, e)
            except Exception as e:  # never break training because of telemetry setup
                log.warning("telemetry backend %s failed to initialise: %s", name, e)
        self._push_all("start")
        self._thread = threading.Thread(target=self._loop, name="lab-telemetry", daemon=True)
        self._thread.start()
        atexit.register(self._atexit)
        log.info("telemetry: run_id=%s backends=%s", self.run_id, [b.name for b in self._backends] or ["none"])
        return self

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.finish("finished")
        else:
            self.finish("failed", error=f"{exc_type.__name__}: {exc}"[:300])
        return False

    def finish(self, status: str = "finished", error: str | None = None):
        """Final status (finished / failed), last push and thread shutdown. Safe to call twice."""
        if self._finished:
            return
        if not self._started:
            self.start()
        self._finished = True
        with self._lock:
            self.status = status if status in ("finished", "failed") else "failed"
            self.error = error
            self._values["end_time_seconds"] = time.time()
            if status == "finished":
                self._values["eta_seconds"] = 0.0
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=15)
        snap = self._push_all("finish")
        for b in self._backends:
            try:
                b.close(snap)
            except Exception as e:
                log.warning("telemetry backend %s close failed: %s", b.name, e)
        log.info("telemetry: run %s -> %s", self.run_id, self.status)

    def _atexit(self):
        if self._started and not self._finished:
            self.finish("failed", error="process exited without finish()")

    # ------------------------------------------------------------------ reporting
    def report(self, epoch=None, global_step=None, train_loss=None, val_loss=None, metric=None,
               samples_per_sec=None, eta_seconds=None, total_epochs=None, total_steps=None, **extra):
        """Update the run state. Cheap: no I/O here; sending happens in the background thread.
        Unknown keyword arguments become extra gauges lab_training_<name>."""
        if not self._started:
            self.start()
        now = time.time()
        with self._lock:
            v = self._values
            for k, x in (("epoch", epoch), ("global_step", global_step), ("train_loss", train_loss),
                         ("val_loss", val_loss), ("primary_metric", metric), ("samples_per_second", samples_per_sec),
                         ("total_epochs", total_epochs), ("total_steps", total_steps)):
                if x is not None:
                    v[k] = float(x)
            for k, x in extra.items():
                if isinstance(x, (int, float)):
                    v[k] = float(x)
            v["heartbeat_timestamp_seconds"] = now
            # progress / ETA
            prog = None
            if v.get("total_steps") and v.get("global_step") is not None:
                prog = v["global_step"] / v["total_steps"]
            elif v.get("total_epochs") and v.get("epoch") is not None:
                prog = v["epoch"] / v["total_epochs"]
            if prog is not None:
                v["progress_ratio"] = max(0.0, min(1.0, prog))
            if prog is not None and self._prog0 is None:
                self._prog0 = (prog, now)
            if eta_seconds is not None:
                v["eta_seconds"] = float(eta_seconds)
            elif prog is not None and self._prog0 is not None and prog > self._prog0[0]:
                p0, t0 = self._prog0
                v["eta_seconds"] = (now - t0) * (1 - prog) / (prog - p0)
            v["gpu_memory_used_bytes"], v["gpu_memory_total_bytes"] = gpu_memory()
            self._dirty = True

    @property
    def values(self) -> dict:
        with self._lock:
            return dict(self._values)

    # ------------------------------------------------------------------ sending
    def _snapshot(self, event) -> Snapshot:
        with self._lock:
            vals = {k: v for k, v in self._values.items() if v is not None and not (isinstance(v, float) and math.isnan(v))}
            self._dirty = False
            return Snapshot(dict(self.labels), self.status, self.primary_metric, vals, event, time.time(), self.error)

    def _push_all(self, event) -> Snapshot:
        snap = self._snapshot(event)
        now = time.time()
        for b in self._backends:
            st = self._fail.setdefault(b.name, {"n": 0, "next": 0.0, "warned": 0.0})
            if event not in ("finish", "start") and now < st["next"]:
                continue
            try:
                b.push(snap)
                if st["n"]:
                    log.warning("telemetry backend %s works again after %d failed attempts", b.name, st["n"])
                st.update(n=0, next=0.0)
            except Exception as e:
                st["n"] += 1
                delay = min(300.0, self.cfg["min_interval_sec"] * 2 ** min(st["n"], 5))
                st["next"] = now + delay
                if now - st["warned"] >= self.cfg["warn_every_sec"] or event == "finish":
                    log.warning("telemetry backend %s unavailable (%s: %s); training continues, retry in %.0fs",
                                b.name, type(e).__name__, e, delay)
                    st["warned"] = now
        self._last_push = now
        return snap

    def _loop(self):
        interval = float(self.cfg["min_interval_sec"])
        keepalive = float(self.cfg.get("keepalive_sec") or 60.0)
        while not self._stop.is_set():
            self._wake.wait(timeout=interval)
            self._wake.clear()
            if self._stop.is_set():
                break
            if self._dirty:
                self._push_all("report")
            elif time.time() - self._last_push >= keepalive:
                self._push_all("heartbeat")
