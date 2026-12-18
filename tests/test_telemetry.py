"""lab_telemetry: works without a server, never breaks training, Pushgateway format, cleanup, dashboard."""
import http.server
import json
import re
import threading
import time
from pathlib import Path

import pytest

from lab_telemetry import METRICS, PREFIX, TrainingReporter, load_config, render
from lab_telemetry.backends import PushgatewayBackend, _path_segment
from lab_telemetry.cleanup import parse_duration, plan

ROOT = Path(__file__).resolve().parents[1]


def _lines(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines()]


class _Gateway:
    """Minimal fake Pushgateway: records PUT/DELETE and serves /api/v1/metrics."""

    def __init__(self, groups=None):
        self.calls, self.groups = [], groups or []
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_PUT(self):
                n = int(self.headers.get("Content-Length", 0))
                outer.calls.append(("PUT", self.path, self.rfile.read(n).decode(), dict(self.headers)))
                self.send_response(200); self.end_headers()

            def do_DELETE(self):
                outer.calls.append(("DELETE", self.path, "", dict(self.headers)))
                self.send_response(202); self.end_headers()

            def do_GET(self):
                body = json.dumps({"status": "success", "data": outer.groups}).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.srv = http.server.HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_port}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()


def test_file_backend_and_finished(tmp_path):
    with TrainingReporter(project="p", domain="hydrology", model_name="m", total_epochs=2, primary_metric="nse",
                          run_dir=tmp_path, backends=["file"], min_interval_sec=0.05) as rep:
        for ep in range(2):
            rep.report(epoch=ep + 0.5, global_step=ep * 10 + 5, train_loss=1.0)
            time.sleep(0.1)
            rep.report(epoch=ep + 1, val_loss=0.5, metric=0.3)
    L = _lines(tmp_path / "telemetry.jsonl")
    assert L[0]["event"] == "start" and L[-1]["event"] == "finish" and L[-1]["status"] == "finished"
    m = L[-1]["metrics"]
    assert m["epoch"] == 2 and m["progress_ratio"] == 1.0 and m["eta_seconds"] == 0 and m["primary_metric"] == 0.3
    lab = L[-1]["labels"]
    assert {"user", "host", "gpu_name", "project", "domain", "model_name", "run_id", "slurm_job_id"} <= set(lab)


def test_exception_marks_failed(tmp_path):
    with pytest.raises(ZeroDivisionError):
        with TrainingReporter(project="p", domain="nlp", model_name="m", run_dir=tmp_path, backends=["file"]) as rep:
            rep.report(epoch=0.1, train_loss=2.0)
            1 / 0
    last = _lines(tmp_path / "telemetry.jsonl")[-1]
    assert last["status"] == "failed" and "ZeroDivisionError" in last["error"]


def test_unreachable_server_does_not_break_training(tmp_path):
    t0 = time.time()
    with TrainingReporter(project="p", domain="d", model_name="m", run_dir=tmp_path, min_interval_sec=0.05,
                          backends=["file", "prometheus_pushgateway"],
                          config={"pushgateway": {"url": "http://127.0.0.1:9", "timeout_sec": 0.5}}) as rep:
        for i in range(200):
            rep.report(epoch=i / 100, global_step=i, train_loss=1.0)   # report() must stay cheap
        report_time = time.time() - t0
    assert report_time < 1.0
    assert _lines(tmp_path / "telemetry.jsonl")[-1]["status"] == "finished"


def test_unknown_or_unavailable_backend_is_skipped(tmp_path):
    with TrainingReporter(project="p", domain="d", model_name="m", run_dir=tmp_path,
                          backends=["mlflow", "prometheus_pushgateway", "file"],
                          config={"pushgateway": {"url": None}}) as rep:
        rep.report(epoch=1, train_loss=1.0)
    assert (tmp_path / "telemetry.jsonl").exists()


def test_pushgateway_format_and_grouping():
    gw = _Gateway()
    try:
        with TrainingReporter(project="lstm", domain="hydrology", model_name="LSTMStreamflow", run_id="u-lstm-1",
                              primary_metric="nse", backends=["prometheus_pushgateway"],
                              config={"pushgateway": {"url": gw.url, "username": "lab", "password": "pw"}},
                              extra_labels={"stage": "pretrain"}) as rep:
            rep.report(epoch=1, total_epochs=4, train_loss=0.5, val_loss=0.4, metric=0.6, samples_per_sec=100)
    finally:
        gw.close()
    puts = [c for c in gw.calls if c[0] == "PUT"]
    assert puts and all(c[1] == "/metrics/job/lab_training/run_id/u-lstm-1" for c in puts)
    assert puts[-1][3]["Authorization"].startswith("Basic ")
    body = puts[-1][2]
    assert re.search(r'lab_training_info\{[^}]*status="finished"[^}]*primary_metric_name="nse"[^}]*\} 1', body)
    assert re.search(r'lab_training_primary_metric\{[^}]*metric_name="nse"[^}]*\} 0\.6', body)
    assert re.search(r'lab_training_status_code\{[^}]*\} 1\.0', body)
    assert 'stage="pretrain"' in body and 'domain="hydrology"' in body
    # status is only a label of lab_training_info (curves must not split when the status changes)
    for line in body.splitlines():
        if line.startswith("lab_training_") and not line.startswith("lab_training_info"):
            assert "status=" not in line
    for line in body.splitlines():             # valid exposition lines
        assert line.startswith("#") or re.match(r'^[a-z_]+\{.*\} [-+0-9.eEInfNa]+$', line), line


def test_render_escapes_and_skips_nan():
    txt = render({"user": 'a"b\\c', "run_id": "r"}, "running", "acc", {"train_loss": float("nan"), "epoch": 1})
    assert 'user="a\\"b\\\\c"' in txt
    assert "lab_training_train_loss" not in txt and "lab_training_epoch{" in txt


def test_path_segment_base64():
    assert _path_segment("run_id", "a/b").startswith("run_id@base64/")
    assert _path_segment("run_id", "plain") == "run_id/plain"
    assert PushgatewayBackend("http://x:9091/").group_url("r1") == "http://x:9091/metrics/job/lab_training/run_id/r1"


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("LAB_TELEMETRY_BACKENDS", "none,file")
    monkeypatch.setenv("LAB_TELEMETRY_PUSHGATEWAY_URL", "http://gw:9091")
    monkeypatch.setenv("LAB_TELEMETRY_MIN_INTERVAL", "3")
    c = load_config({"backends": ["prometheus_pushgateway"], "pushgateway": {"url": "http://other"}})
    assert c["backends"] == ["none", "file"] and c["pushgateway"]["url"] == "http://gw:9091"
    assert c["min_interval_sec"] == 3.0


def test_jupyterhub_user_label(monkeypatch, tmp_path):
    monkeypatch.setenv("JUPYTERHUB_USER", "student42")
    monkeypatch.setenv("SLURM_JOB_ID", "777")
    rep = TrainingReporter(project="p", domain="d", model_name="m", run_dir=tmp_path, backends=["none"])
    assert rep.labels["user"] == "student42" and rep.labels["slurm_job_id"] == "777"
    assert rep.run_id.startswith("student42-p-")


def test_cleanup_plan_and_delete():
    now = 1_000_000.0

    def grp(run, status, hb, end=None):
        g = {"labels": {"job": "lab_training", "run_id": run},
             "lab_training_info": {"metrics": [{"labels": {"status": status}, "value": "1"}]},
             "lab_training_heartbeat_timestamp_seconds": {"metrics": [{"value": str(hb)}]},
             "push_time_seconds": {"metrics": [{"value": str(hb)}]}}
        if end:
            g["lab_training_end_time_seconds"] = {"metrics": [{"value": str(end)}]}
        return g

    groups = [grp("old-done", "finished", now - 8 * 3600, now - 7 * 3600),
              grp("new-done", "failed", now - 600, now - 600),
              grp("lost", "running", now - 30 * 3600),
              grp("alive", "running", now - 60),
              {"labels": {"job": "other", "run_id": "x"}}]
    todo = plan(groups, "lab_training", parse_duration("6h"), parse_duration("24h"), now=now)
    assert sorted(t["run_id"] for t in todo) == ["lost", "old-done"]
    assert parse_duration("90m") == 5400 and parse_duration("2d") == 172800

    from lab_telemetry.cleanup import cleanup_once
    gw = _Gateway([grp("lost", "running", time.time() - 48 * 3600)])
    try:
        cleanup_once(gw.url, dry_run=True)
        assert not [c for c in gw.calls if c[0] == "DELETE"]
        cleanup_once(gw.url)
        assert [c[1] for c in gw.calls if c[0] == "DELETE"] == ["/metrics/job/lab_training/run_id/lost"]
    finally:
        gw.close()


def test_dashboard_uses_only_exported_metrics():
    dash = json.loads((ROOT / "monitoring" / "grafana" / "dashboards" / "lab_training.json").read_text())
    exprs = [t["expr"] for p in dash["panels"] for t in p.get("targets", [])]
    exprs += [v["definition"] for v in dash["templating"]["list"]]
    used = {m for e in exprs for m in re.findall(r"\b(lab_training_[a-z_]+)", e)}
    exported = {PREFIX + k for k in METRICS}
    assert used and used <= exported, used - exported
    labels = {lab for e in exprs for lab in re.findall(r"(\w+)=~?\"", e)}
    assert labels <= {"domain", "user", "project", "status"}
    assert all(t["datasource"]["uid"] == "prometheus" for p in dash["panels"] for t in p["targets"])


def test_lab_telemetry_has_no_project_imports():
    for f in (ROOT / "src" / "lab_telemetry").glob("*.py"):
        assert "lstm_transfer_cluster_test" not in f.read_text(), f
