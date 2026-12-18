"""Run directories, logging, JSON/CSV history, status files and run discovery (RESUME, FT, compare)."""
from __future__ import annotations

import csv
import json
import logging
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

PKG_LOGGER = "lstm_transfer_cluster_test"
log = logging.getLogger(__name__)

CHECKPOINT = "checkpoint_last.pt"
STATUS = "status.json"


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def save_json(obj, path):
    """Atomic JSON write (numpy-aware, like the reference fine-tuning ``save_json``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    os.replace(tmp, path)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def atomic_torch_save(obj, path):
    import torch
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    os.close(fd)
    torch.save(obj, tmp)
    os.replace(tmp, path)


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def new_run_dir(parent, prefix: str) -> Path:
    """Create ``parent/<prefix><timestamp>``; runs started in the same second (job arrays) get _2, _3..."""
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    base = f"{prefix}{timestamp()}"
    for k in range(1, 1000):
        d = parent / (base if k == 1 else f"{base}_{k}")
        try:
            d.mkdir()
            return d
        except FileExistsError:
            continue
    raise RuntimeError(f"cannot create a run dir in {parent}")


# --------------------------------------------------------------------------- logging
class _StdoutHandler(logging.StreamHandler):
    """Writes to the *current* sys.stdout (Jupyter replaces it per cell)."""

    def emit(self, record):
        self.stream = sys.stdout
        super().emit(record)


def setup_logging(run_dir=None, level=logging.INFO) -> logging.Logger:
    """Package logger -> stdout (+ <run_dir>/train.log). Idempotent: re-running a notebook cell
    replaces the previous run's file handler instead of stacking handlers."""
    lg = logging.getLogger(PKG_LOGGER)
    lg.setLevel(level)
    lg.propagate = False
    for h in list(lg.handlers):
        if getattr(h, "_lstm_handler", False):
            lg.removeHandler(h)
            h.close()
    sh = _StdoutHandler()
    sh.setFormatter(logging.Formatter("%(message)s"))
    sh._lstm_handler = True
    lg.addHandler(sh)
    if run_dir is not None:
        fh = logging.FileHandler(Path(run_dir) / "train.log")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"))
        fh._lstm_handler = True
        lg.addHandler(fh)
    for name in ("lab_telemetry",):
        tl = logging.getLogger(name)
        tl.setLevel(logging.INFO)
        tl.propagate = False
        for h in list(tl.handlers):
            if getattr(h, "_lstm_handler", False):
                tl.removeHandler(h)
        for h in lg.handlers:
            tl.addHandler(h)
    return lg


# --------------------------------------------------------------------------- history / status
class HistoryWriter:
    """Per-epoch history mirrored to history.csv and history.json in the run dir."""

    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)

    def write(self, rows: list[dict]):
        if not rows:
            return
        keys = list(dict.fromkeys(k for r in rows for k in r))
        tmp = self.run_dir / "history.csv.tmp"
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, self.run_dir / "history.csv")
        save_json(rows, self.run_dir / "history.json")


def write_status(run_dir, status: str, **info):
    save_json({"status": status, "updated": datetime.now().isoformat(timespec="seconds"), **info},
              Path(run_dir) / STATUS)


def read_status(run_dir) -> dict:
    p = Path(run_dir) / STATUS
    return load_json(p) if p.exists() else {}


# --------------------------------------------------------------------------- discovery
def runs_base(runs_root, smoke: bool) -> Path:
    return Path(runs_root) / ("smoke" if smoke else "")


def pretrain_parent(runs_root, smoke, exp_name, variant, n_basins, seed) -> Path:
    return runs_base(runs_root, smoke) / "pretrain" / exp_name / variant / f"n{n_basins}" / f"seed{seed}"


def finetune_parent(runs_root, smoke, ft_exp, ft_variant, n_basins, seed) -> Path:
    return runs_base(runs_root, smoke) / "finetune" / ft_exp / ft_variant / f"n{n_basins}" / f"seed{seed}"


def list_runs(parent, pattern="*", statuses=None, require=()) -> list[Path]:
    """Run dirs under ``parent`` (any depth matching ``pattern``), newest first by name/mtime."""
    parent = Path(parent)
    if not parent.exists():
        return []
    out = []
    for p in parent.glob(pattern):
        if not p.is_dir() or not (p / STATUS).exists():
            continue
        if statuses and read_status(p).get("status") not in statuses:
            continue
        if any(not (p / r).exists() for r in require):
            continue
        out.append(p)
    return sorted(out, key=lambda p: (p.name, p.stat().st_mtime), reverse=True)


def find_resumable(parent, prefix: str) -> Path | None:
    """Newest unfinished run in ``parent`` whose name starts with ``prefix`` and has a checkpoint."""
    for p in list_runs(parent, f"{prefix}*", require=(CHECKPOINT,)):
        if read_status(p).get("status") not in ("finished",):
            return p
    return None


def rel_to(path, root) -> str:
    try:
        return str(Path(path).resolve().relative_to(Path(root).resolve()))
    except ValueError:
        return str(Path(path).resolve())


def resolve_run(path, runs_root) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else (Path(runs_root) / p)
