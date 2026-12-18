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
