"""Shared fixtures: a synthetic Caravan tree + UBA CSVs (tests/fixtures/synthetic.py), prepared once per
session, and settings pointing at them. Everything runs on CPU in a temporary directory."""
from __future__ import annotations

import logging

import pytest
import yaml

from lstm_transfer_cluster_test import constants as C
from lstm_transfer_cluster_test import prepare as P
from lstm_transfer_cluster_test.settings import load_settings
from tests.fixtures.synthetic import make_caravan, make_uba

SAMPLE_SIZES = [4, 8, 12]


@pytest.fixture(scope="session")
def data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    info = make_caravan(root / "Caravan-Jan25-csv", n_per_region=3)
    make_uba(root / "input_data_uba")
    return root, info


@pytest.fixture(scope="session")
def prepared(data_root):
    root, info = data_root
    out = P.default_prepared_dir(root / "prepared")
    meta = P.run_prepare(root / "Caravan-Jan25-csv", out, workers=2, sample_sizes=SAMPLE_SIZES)
    return out, meta, info


@pytest.fixture(scope="session")
def settings(data_root, prepared, tmp_path_factory):
    root, _ = data_root
    runs = tmp_path_factory.mktemp("runs")
    cfg = {"paths": {"data_root": str(root), "runs_root": str(runs)},
           "compute": {"device": "cpu", "num_workers": 0, "amp": "none"},
           "telemetry": {"backends": ["file"], "project": "lstm-transfer-test", "domain": "hydrology",
                         "min_interval_sec": 0.2}}
    fp = runs / "settings.yaml"
    fp.write_text(yaml.safe_dump(cfg))
    s = load_settings(fp)
    logging.getLogger("lstm_transfer_cluster_test").setLevel(logging.WARNING)
    return s


def tiny_pretrain_cfg(**kw) -> C.PretrainConfig:
    base = dict(n_basins=4, epochs=3, batch=32, max_steps_per_epoch=4, max_val_steps=4, num_workers=0, amp="none",
                hidden=16)
    base.update(kw)
    return C.PretrainConfig.create(smoke=False, **base)


@pytest.fixture(autouse=True)
def _no_telemetry_env(monkeypatch):
    for k in ("LAB_TELEMETRY_BACKENDS", "LAB_TELEMETRY_PUSHGATEWAY_URL", "LAB_TELEMETRY_MIN_INTERVAL",
              "DATA_ROOT", "RUNS_ROOT", "LSTM_SETTINGS"):
        monkeypatch.delenv(k, raising=False)
