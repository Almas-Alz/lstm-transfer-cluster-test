"""ray_runner without a Ray cluster: archive unpacking + checksums, run-dir backup round trip, CPU sizing,
and NTrainer.run called directly (as the Ray actor would) on the synthetic data, incl. restore from a backup."""
from __future__ import annotations

import hashlib
import io
import tarfile

import pytest

from lstm_transfer_cluster_test import compare as CMP
from lstm_transfer_cluster_test import pipelines as PL
from lstm_transfer_cluster_test import ray_runner as RR


def _tar(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_extract_archive_checks_sums(tmp_path):
    payload = b"a,b\n1,2\n"
    sums = f"{hashlib.sha256(payload).hexdigest()}  input_data_uba/attributes.csv\n".encode()
    RR.extract_archive(_tar({"input_data_uba/attributes.csv": payload, "SHA256SUMS": sums}), tmp_path / "ok")
    assert (tmp_path / "ok" / "input_data_uba" / "attributes.csv").read_bytes() == payload
    with pytest.raises(RuntimeError, match="checksum"):
        RR.extract_archive(_tar({"input_data_uba/attributes.csv": b"changed", "SHA256SUMS": sums}), tmp_path / "bad")


def test_pack_unpack_roundtrip(tmp_path):
    src, dst = tmp_path / "worker", tmp_path / "notebook"
    assert RR.pack_runs(src, 7, 42, smoke=True) is None
    pre, ft = (src / d for d in RR.run_subdirs(src, 7, 42, smoke=True))
    (pre / "seq30_hid64_x").mkdir(parents=True)
    (pre / "seq30_hid64_x" / "history.json").write_text("[]")
    (pre / "seq30_hid64_x" / "checkpoint_last.pt.tmp").write_text("partial")
    (ft / "seq30_hid64_y").mkdir(parents=True)
    (ft / "seq30_hid64_y" / "train.log").write_text("log")
    other = src / "smoke" / "pretrain" / "x" / "y" / "n8" / "seed42" / "r"          # another N: not packed
    other.mkdir(parents=True)
    (other / "f").write_text("x")
    assert RR.unpack_runs(RR.pack_runs(src, 7, 42, smoke=True), dst) == 2
    files = sorted(p.relative_to(dst).as_posix() for p in dst.rglob("*") if p.is_file())
    assert files == [p.relative_to(src).as_posix() for p in (ft / "seq30_hid64_y" / "train.log",
                                                             pre / "seq30_hid64_x" / "history.json")]


def test_auto_num_cpus():
    head = {"head": True, "CPU": 2, "GPU": 1}
    assert RR.auto_num_cpus([head, {"head": False, "CPU": 8, "GPU": 1}, {"head": False, "CPU": 6, "GPU": 1}]) == 4
    assert RR.auto_num_cpus([head, {"head": False, "CPU": 3, "GPU": 1}]) == 3      # > head CPUs: head not used
    assert RR.auto_num_cpus([{"head": True, "CPU": 12, "GPU": 1}]) == 4            # single-node cluster
    assert RR.auto_num_cpus([{"head": True, "CPU": 2, "GPU": 0}]) == 1


def test_ntrainer_run_backup_restore(settings, data_root, tmp_path, monkeypatch):
    monkeypatch.setenv("JUPYTERHUB_USER", "pytest")
    root, _ = data_root
    assert RR.data_complete(root)
    compute = {"device": "cpu", "num_workers": 0, "amp": "none"}
    telemetry = {"backends": ["file"], "project": "lstm-transfer-test", "domain": "hydrology"}

    t = RR.NTrainer(4, seed=42, smoke=True, compute=compute, telemetry=telemetry, work_root=str(tmp_path / "w1"))
    out = t.run(shared_dir=str(root))
    assert t.phase == "done" and t.error is None
    assert out["pretrain_summary"]["n_basins"] == 4
    assert out["finetune_results"]["pretrained_run_dir"] == out["pretrain_run"]
    assert set(out["finetune_results"]["test"]) == {"finetuned", "zero_shot"}

    snap = t.snapshot()
    assert snap["progress"]["pretrain"]["epoch"] == 2 and snap["progress"]["finetune"]["epoch"] >= 1
    results = tmp_path / "results"
    RR.unpack_runs(snap["blob"], results)
    st = RR.local_status(results, 4, 42, smoke=True)
    assert st["pretrain"] is not None and st["finetune"] is not None
    assert st["pretrain"].relative_to(results).as_posix() == out["pretrain_run"]
    hist = CMP.load_history(st["pretrain"])
    assert hist["epochs_run"] == 2 and hist["best_epoch"] in (1, 2)

    # a new actor elsewhere, restored from the backup: finds both finished runs, trains nothing
    monkeypatch.setattr(PL, "run_pretrain", lambda *a, **k: pytest.fail("pretraining repeated"))
    monkeypatch.setattr(PL, "run_finetune", lambda *a, **k: pytest.fail("fine-tuning repeated"))
    t2 = RR.NTrainer(4, seed=42, smoke=True, compute=compute, telemetry=telemetry, work_root=str(tmp_path / "w2"))
    out2 = t2.run(shared_dir=str(root), restore=RR.pack_runs(results, 4, 42, smoke=True))
    assert out2["pretrain_run"] == out["pretrain_run"] and out2["finetune_run"] == out["finetune_run"]


def test_ntrainer_reports_missing_data(tmp_path, monkeypatch):
    monkeypatch.setenv("JUPYTERHUB_USER", "pytest")
    t = RR.NTrainer(4, smoke=True, work_root=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="no data on the worker"):
        t.run(shared_dir=str(tmp_path / "nothing"))
    assert t.phase == "failed" and "FileNotFoundError" in t.error


class _FakeTrack:
    """Stands in for dgx_monitor.track: records every call."""

    def __init__(self, strict=False, explode=False):
        self.events, self.strict, self.explode = [], strict, explode

    def __call__(self, name, kind="train"):
        fake = self

        class Run:
            def log(self, step, loss=None, lr=None, gpu_mb=None, **extra):
                if fake.explode:
                    raise RuntimeError("monitor server down")
                if fake.strict and extra:
                    raise TypeError(f"unexpected {sorted(extra)}")
                if lr is not None:
                    extra["lr"] = lr
                fake.events.append(("log", name, step, {"loss": loss, "gpu_mb": gpu_mb, **extra}))

        class CM:
            def __enter__(self):
                fake.events.append(("open", name, kind))
                return Run()

            def __exit__(self, et, ev, tb):
                fake.events.append(("close", name, et.__name__ if et else None))
                return False

        return CM()


def _rows(*eps):
    return [{"epoch": e, "train_loss": 1.0 / e, "val_loss": 2.0 / e, "val_nse_median": 0.1 * e} for e in eps]


def test_track_monitor_stages_and_dedup():
    t = _FakeTrack()
    m = RR.TrackMonitor(t, log=lambda *_: None)
    m.update(100, {"pretrain_rows": _rows(1), "gpu_mb": 300})
    m.update(100, {"pretrain_rows": _rows(1, 2, 3), "gpu_mb": 310})          # epochs 2, 3 only once
    m.update(100, {"pretrain_rows": _rows(1, 2, 3), "finetune_rows": _rows(1)})
    m.finish(100)
    names = [e[1] for e in t.events if e[0] == "open"]
    assert names == ["LSTMStreamflow pretrain N=100", "LSTMStreamflow finetune UBA N=100"]
    assert [e[2] for e in t.events if e[0] == "log" and "pretrain" in e[1]] == [1, 2, 3]
    first = next(e for e in t.events if e[0] == "log")
    assert first[3] == {"loss": 1.0, "gpu_mb": 300, "val_loss": 2.0, "val_nse": 0.1}
    assert [e for e in t.events if e[0] == "close"] == [("close", "LSTMStreamflow pretrain N=100", None),
                                                        ("close", "LSTMStreamflow finetune UBA N=100", None)]


def test_track_monitor_fallbacks():
    t = _FakeTrack(strict=True)                                              # only loss/lr/gpu_mb accepted
    m = RR.TrackMonitor(t, log=lambda *_: None)
    m.update(5, {"pretrain_rows": _rows(1, 2)})
    m.finish_all(KeyboardInterrupt())
    assert [e[3] for e in t.events if e[0] == "log"] == [{"loss": 1.0, "gpu_mb": None}, {"loss": 0.5, "gpu_mb": None}]
    assert t.events[-1] == ("close", "LSTMStreamflow pretrain N=5", "KeyboardInterrupt")

    msgs = []
    m = RR.TrackMonitor(_FakeTrack(explode=True), log=msgs.append)
    m.update(5, {"pretrain_rows": _rows(1)})                                 # must not raise
    m.update(5, {"pretrain_rows": _rows(1, 2)})
    assert m.broken and len(msgs) == 1 and "switched off" in msgs[0]


def test_multiple_epochs_between_polls():
    rows = _rows(1, 2)
    for row, peak in zip(rows, (310, 320)):
        row.update(lr=1e-4, gpu_mb=peak)
    progress = dict(host="worker", elapsed=15, pretrain_rows=rows, finetune_rows=_rows(1), gpu_mb=350)
    seen = {}
    lines = [RR._fmt_progress(100, event) for event in RR._new_epochs(progress, seen)]
    assert len(lines) == 3 and "310.0 MiB" in lines[0] and "320.0 MiB" in lines[1]
    assert "finetune ep 1" in lines[2]
    assert not list(RR._new_epochs(progress, seen))

    track = _FakeTrack(strict=True)
    monitor = RR.TrackMonitor(track)
    monitor.update(100, progress)
    monitor.update(100, progress)
    monitor.finish_all()
    logs = [e[3] for e in track.events if e[0] == "log"]
    assert [r["gpu_mb"] for r in logs] == [310, 320, 350]
    assert logs[0]["lr"] == logs[1]["lr"] == 1e-4
