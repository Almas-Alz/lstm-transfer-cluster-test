"""Paths and runtime settings from ``config/settings.yaml`` with environment overrides.

Lookup order for the settings file:
1. ``$LSTM_SETTINGS`` (explicit path);
2. ``<repo>/config/settings.yaml``;
3. ``<repo>/config/settings.example.yaml`` (template, with a warning).

Environment variables override single values (DATA_ROOT, RUNS_ROOT, CARAVAN_DIR, PREPARED_ROOT,
UBA_DIR, LSTM_DEVICE, LSTM_NUM_WORKERS, LSTM_AMP). Telemetry env overrides (LAB_TELEMETRY_*) are
applied by ``lab_telemetry`` itself. Nothing here depends on ~/.bashrc.
"""
from __future__ import annotations

import copy
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger(__name__)

_ENV_PATHS = {
    "data_root": "DATA_ROOT",
    "runs_root": "RUNS_ROOT",
    "caravan_dir": "CARAVAN_DIR",
    "prepared_root": "PREPARED_ROOT",
    "uba_dir": "UBA_DIR",
}
_DEFAULTS: dict[str, Any] = {
    "paths": {
        "data_root": "~/data",
        "runs_root": "runs",
        "caravan_dir": "{data_root}/Caravan-Jan25-csv",
        "prepared_root": "{data_root}/prepared",
        "uba_dir": "{data_root}/input_data_uba",
    },
    "uba": {"column_map": {}, "basin_id": "ubakz_0"},
    "compute": {"device": "auto", "num_workers": "auto", "amp": "none"},
    "telemetry": {"backends": ["file"], "project": "lstm-transfer", "domain": "hydrology"},
}


def find_repo_root() -> Path:
    """Repository root: $LSTM_PROJECT_ROOT, else the source checkout, else walk up from cwd."""
    env = os.environ.get("LSTM_PROJECT_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists() and (parent / "config").is_dir():
            return parent
    cwd = Path.cwd().resolve()
    for parent in [cwd, *cwd.parents]:
        if (parent / "config" / "settings.example.yaml").exists():
            return parent
    return cwd


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def _resolve_path(value: str, repo_root: Path, data_root: Path | None = None) -> Path:
    s = str(value)
    if data_root is not None:
        s = s.replace("{data_root}", str(data_root))
    p = Path(os.path.expandvars(s)).expanduser()
    if not p.is_absolute():
        p = repo_root / p
    return p.resolve()


@dataclass
class Settings:
    repo_root: Path
    settings_file: Path | None
    data_root: Path
    runs_root: Path
    caravan_dir: Path
    prepared_root: Path
    uba_dir: Path
    uba_column_map: dict[str, str] = field(default_factory=dict)
    uba_basin_id: str = "ubakz_0"
    device: str = "auto"
    num_workers: str | int = "auto"
    amp: str = "none"
    telemetry: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> str:
        rows = [
            ("settings file", self.settings_file or "(defaults)"),
            ("data_root", self.data_root),
            ("caravan_dir", self.caravan_dir),
            ("prepared_root", self.prepared_root),
            ("uba_dir", self.uba_dir),
            ("runs_root", self.runs_root),
            ("device / workers / amp", f"{self.device} / {self.num_workers} / {self.amp}"),
            ("telemetry backends", self.telemetry.get("backends")),
        ]
        return "\n".join(f"  {k:24s} {v}" for k, v in rows)


def load_settings(path: str | os.PathLike | None = None) -> Settings:
    repo_root = find_repo_root()
    cfg = copy.deepcopy(_DEFAULTS)
    candidates: list[Path] = []
    if path is not None:
        candidates.append(Path(path).expanduser())
    elif os.environ.get("LSTM_SETTINGS"):
        candidates.append(Path(os.environ["LSTM_SETTINGS"]).expanduser())
    else:
        candidates += [repo_root / "config" / "settings.yaml", repo_root / "config" / "settings.example.yaml"]

    settings_file = None
    for c in candidates:
        if c.exists():
            with open(c) as f:
                _deep_update(cfg, yaml.safe_load(f) or {})
            settings_file = c.resolve()
            if c.name == "settings.example.yaml":
                log.warning("config/settings.yaml not found - using the template %s", c)
            break
    else:
        if path is not None or os.environ.get("LSTM_SETTINGS"):
            raise FileNotFoundError(f"settings file not found: {candidates[0]}")

    p = cfg["paths"]
    for key, env in _ENV_PATHS.items():
        if os.environ.get(env):
            p[key] = os.environ[env]
    data_root = _resolve_path(p["data_root"], repo_root)
    paths = {k: _resolve_path(p[k], repo_root, data_root) for k in _ENV_PATHS}

    comp = cfg.get("compute", {})
    device = os.environ.get("LSTM_DEVICE", comp.get("device", "auto"))
    num_workers = os.environ.get("LSTM_NUM_WORKERS", comp.get("num_workers", "auto"))
    if isinstance(num_workers, str) and num_workers.strip().isdigit():
        num_workers = int(num_workers)
    amp = str(os.environ.get("LSTM_AMP", comp.get("amp", "none")) or "none").lower()

    uba = cfg.get("uba", {}) or {}
    return Settings(
        repo_root=repo_root,
        settings_file=settings_file,
        uba_column_map=dict(uba.get("column_map") or {}),
        uba_basin_id=str(uba.get("basin_id") or "ubakz_0"),
        device=str(device),
        num_workers=num_workers,
        amp=amp,
        telemetry=dict(cfg.get("telemetry") or {}),
        raw=cfg,
        **paths,
    )
