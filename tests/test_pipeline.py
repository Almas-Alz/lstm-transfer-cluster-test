"""End-to-end on synthetic data, CPU: pretrain (+ interrupt/resume) -> fine-tuning on UBA CSVs."""
import json
import pickle
import shutil

import numpy as np
import pytest
import sklearn.preprocessing
import torch

from lstm_transfer_cluster_test import constants as C
from lstm_transfer_cluster_test import pipelines as PL
from lstm_transfer_cluster_test import scaling
from tests.conftest import tiny_pretrain_cfg


class Interrupt(Exception):
    pass


class CrashInSecondEpoch:
    """Fake reporter: raises while epoch 2 is running (after checkpoint of epoch 1)."""

    def report(self, epoch=None, **kw):
        if epoch is not None and 1.0 < epoch < 3.0 and kw.get("val_loss") is None:
            raise Interrupt


@pytest.fixture(scope="module")
def pretrain_run(settings):
    sess = PL.run_pretrain(tiny_pretrain_cfg(), settings)
    return sess


def test_pretrain_artifacts(pretrain_run):
    rd = pretrain_run.run_dir
    for f in PL.REFERENCE_ARTIFACTS + ["history.csv", "history.json", "train.log", "telemetry.jsonl",
                                       "checkpoint_last.pt", "summary.json", "data_ranges.json", "status.json"]:
        assert (rd / f).exists(), f
    fs = json.loads((rd / "feature_static_config.json").read_text())
    assert fs["input_size"] == 13 and fs["features"] == C.FEATURES and fs["static"] == C.STATIC
    assert json.loads((rd / "status.json").read_text())["status"] == "finished"
    res = json.loads((rd / "results_pretrain_basins_testyears.json").read_text())
    assert set(res) >= {"history", "test_results"}
    tel = [json.loads(l) for l in (rd / "telemetry.jsonl").read_text().splitlines()]
    assert tel[-1]["status"] == "finished" and tel[-1]["labels"]["domain"] == "hydrology"
    assert tel[-1]["labels"]["run_id"] == pretrain_run.run_id


def test_resume_equals_uninterrupted(settings, pretrain_run):
    cfg = tiny_pretrain_cfg()
    sess = PL.start_pretrain(cfg, settings)
    PL.load_pretrain_data(sess)
    PL.prepare_pretrain(sess)
    with pytest.raises(Interrupt):
        PL.train_pretrain(sess, reporter=CrashInSecondEpoch())
    ck = torch.load(sess.run_dir / "checkpoint_last.pt", weights_only=False)
    assert ck["epoch"] == 1

    sess2 = PL.start_pretrain(tiny_pretrain_cfg(), settings, resume=True)
    assert sess2.run_dir == sess.run_dir and sess2.resumed and sess2.run_id == sess.run_id
    PL.load_pretrain_data(sess2)
    PL.prepare_pretrain(sess2)
    hist = PL.train_pretrain(sess2)
    assert hist["epochs_run"] == cfg.epochs
    a = torch.load(pretrain_run.run_dir / "model_state.pt")
    b = torch.load(sess2.run_dir / "model_state.pt")
    for k in a:
        assert torch.equal(a[k], b[k]), k
    rows = json.loads((sess2.run_dir / "history.json").read_text())
    assert [r["epoch"] for r in rows] == [1, 2, 3]


def test_resume_auto(settings, pretrain_run):
    cfg = tiny_pretrain_cfg(seed=7)                 # no runs for seed 7 yet -> new run
    s1 = PL.start_pretrain(cfg, settings, resume="auto")
    assert not s1.resumed
    PL.load_pretrain_data(s1); PL.prepare_pretrain(s1)
    with pytest.raises(Interrupt):
        PL.train_pretrain(s1, reporter=CrashInSecondEpoch())
    s2 = PL.start_pretrain(tiny_pretrain_cfg(seed=7), settings, resume="auto")
    assert s2.resumed and s2.run_dir == s1.run_dir


def test_resume_refuses_other_config(settings, pretrain_run):
    with pytest.raises((ValueError, FileNotFoundError)):
        PL.start_pretrain(tiny_pretrain_cfg(batch=64), settings, resume=pretrain_run.run_dir)


def test_finetune_uses_pretrain_scalers_and_strict_load(settings, pretrain_run, monkeypatch):
    # any attempt to fit a scaler during fine-tuning fails the test
    def boom(*a, **k):
        raise AssertionError("a scaler was fitted during fine-tuning")
    for cls in (sklearn.preprocessing.StandardScaler, sklearn.preprocessing.RobustScaler, sklearn.preprocessing.MinMaxScaler):
        for m in ("fit", "partial_fit", "fit_transform"):
            if hasattr(cls, m):
                monkeypatch.setattr(cls, m, boom)
    monkeypatch.setattr(scaling, "fit_scalers", boom)
    monkeypatch.setattr(scaling, "fit_scalers_large", boom)
    monkeypatch.setattr(PL, "fit_scalers_large", boom)

    cfg = C.FinetuneConfig.create(epochs=2, max_steps_per_epoch=5)
    sess = PL.run_finetune(cfg, settings, pretrained_run=pretrain_run.run_dir)
    with open(pretrain_run.run_dir / "scalers.pkl", "rb") as f:
        pre = pickle.load(f)
    for a, b in zip(pre, sess.scalers):
        if a is None:
            assert b is None
        else:
            np.testing.assert_array_equal(a.mean_, b.mean_)
            np.testing.assert_array_equal(a.scale_, b.scale_)
    # FT datasets are scaled with the pretrain scaler
    tr = sess.datasets["train"]
    raw = sess.frames["train"].sort_values("date")
    first = raw[C.FEATURES].iloc[:1].to_numpy(np.float64)
    np.testing.assert_allclose(tr.X[0], pre[0].transform(first)[0], rtol=1e-5, atol=1e-5)
    rd = sess.run_dir
    for f in ["model_state.pt", "scalers.pkl", "config.json", "feature_static_config.json", "basin_std.json",
              "basin_payload.json", "ft_history.json", "results_uba_test.json", "predictions_test.csv",
              "uba_validation.json", "telemetry.jsonl"]:
        assert (rd / f).exists(), f
    c = json.loads((rd / "config.json").read_text())
    assert c["n_pretrain_basins"] == 4
    # the FT run's scalers.pkl holds the same (pretrain) scalers
    with open(rd / "scalers.pkl", "rb") as f:
        saved = pickle.load(f)
    for a, b in zip(pre, saved):
        if a is not None:
            np.testing.assert_array_equal(a.mean_, b.mean_)
            np.testing.assert_array_equal(a.scale_, b.scale_)


def test_finetune_strict_load_rejects_foreign_weights(settings, pretrain_run, tmp_path):
    bad = settings.runs_root / "foreign_run"
    shutil.copytree(pretrain_run.run_dir, bad)
    st = torch.load(bad / "model_state.pt")
    st["extra.weight"] = torch.zeros(1)
    torch.save(st, bad / "model_state.pt")
    sess = PL.start_finetune(C.FinetuneConfig.create(epochs=1), settings, pretrained_run=bad)
    PL.load_uba(sess)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        PL.prepare_finetune(sess)
