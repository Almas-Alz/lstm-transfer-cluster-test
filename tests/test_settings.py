"""Paths come from settings.yaml with environment overrides (no ~/.bashrc, no Colab paths)."""
from pathlib import Path

import yaml

from lstm_transfer_cluster_test.settings import load_settings

ROOT = Path(__file__).resolve().parents[1]


def test_env_overrides(tmp_path, monkeypatch):
    fp = tmp_path / "s.yaml"
    fp.write_text(yaml.safe_dump({"paths": {"data_root": "/somewhere", "runs_root": "runs"}}))
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "d"))
    monkeypatch.setenv("RUNS_ROOT", str(tmp_path / "r"))
    s = load_settings(fp)
    assert s.data_root == tmp_path / "d" and s.runs_root == tmp_path / "r"
    assert s.uba_dir == tmp_path / "d" / "input_data_uba"
    assert s.caravan_dir == tmp_path / "d" / "Caravan-Jan25-csv"


def test_template_is_valid_and_complete():
    t = yaml.safe_load((ROOT / "config" / "settings.example.yaml").read_text())
    assert {"paths", "uba", "compute", "telemetry"} <= set(t)


def test_no_colab_paths_in_code():
    files = list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").glob("*")) + list((ROOT / "notebooks").glob("*.ipynb"))
    for f in files:
        txt = f.read_text()
        assert "/content/drive" not in txt and "google.colab" not in txt, f
