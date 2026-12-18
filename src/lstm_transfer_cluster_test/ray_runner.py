"""Training on the DGX Spark Ray cluster (JupyterHub notebook -> Ray Client -> GPU workers).

Facts of that cluster (standalone/reference/*.md) this module is built around:

* the notebook pod has no GPU; GPUs (1 x GB10 per node, 6 nodes) belong to Ray worker pods;
* Ray workers do NOT see the notebook's /home/jovyan or /research/spark-NN; they only see the
  read-only /shared/datasets. So data goes to the workers either from /shared/datasets (if the admin
  published it) or once through the Ray object store; results come back through Ray and are saved by
  the notebook (e.g. under /research/spark-04);
* the notebook is the Ray Client driver: if its kernel dies, its actors die too.

Design: one Ray actor with ``num_gpus=1`` per N runs pretraining + fine-tuning (the same pipeline
functions as everywhere else) in a node-local work dir. The notebook polls each actor every
``backup_every`` seconds and stores a snapshot of the run dirs (checkpoint_last.pt, history, logs,
telemetry) in ``results_dir``. A new launch for the same N sends that snapshot back to the new actor,
which resumes from the last saved epoch on any free node.

Only ``launch``/``probe`` need ``ray`` on the notebook side; the worker side imports the project code
shipped with ``runtime_env.py_modules``.
"""
from __future__ import annotations

import fcntl
import hashlib
import io
import json
import math
import os
import shutil
import socket
import sys
import tarfile
import threading
import time
import traceback
from pathlib import Path

from . import constants as C

DEFAULT_ADDRESS = "ray://dgx-ray-pytorch-head-svc.dgx-ray-test.svc:10001"
RAY_VERSION = "2.46.0"
DEFAULT_SHARED_DATA = "/shared/datasets/lstm_transfer"
PREPARED_NAME = f"caravan5_filterseq{C.FILTER_SEQ_LEN}_h{C.FILTER_HORIZON}"   # = prepare.default_prepared_dir
HISTORY_KEYS = ("epoch", "train_loss", "val_loss", "val_nse_median", "best_val", "epoch_seconds", "lr", "gpu_mb")
WORKER_PACKAGES = {"numpy": "numpy", "pandas": "pandas>=2.2", "pyarrow": "pyarrow>=17", "sklearn": "scikit-learn",
                   "tqdm": "tqdm", "yaml": "pyyaml", "psutil": "psutil"}


# =========================================================================== helpers (both sides)
def sha256_file(path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def data_complete(root) -> bool:
    root = Path(root)
    return ((root / "prepared" / PREPARED_NAME / "dynamic.parquet").exists()
            and (root / "input_data_uba" / "dynamic_forcings.csv").exists()
            and (root / "input_data_uba" / "attributes.csv").exists())


def extract_archive(archive, dest, verify=True):
    """Unpack cluster_data.tar into ``dest`` and check SHA256SUMS (raises on mismatch)."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    src = io.BytesIO(archive) if isinstance(archive, (bytes, bytearray)) else archive
    kw = {"fileobj": src} if isinstance(src, io.BytesIO) else {"name": str(src)}
    with tarfile.open(mode="r", **kw) as t:
        if hasattr(tarfile, "data_filter"):
            t.extractall(dest, filter="data")
        else:
            t.extractall(dest)
    if verify and (dest / "SHA256SUMS").exists():
        bad = []
        for line in (dest / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            if sha256_file(dest / name.strip()) != digest:
                bad.append(name.strip())
        if bad:
            raise RuntimeError(f"checksum mismatch after unpacking: {bad}")


def run_subdirs(runs_root, n: int, seed: int, smoke: bool) -> list[Path]:
    """Directories (relative to runs_root) that hold everything of one N: pretrain + fine-tuning."""
    base = Path("smoke") if smoke else Path()
    return [base / "pretrain" / C.EXP_NAME / C.VARIANT / f"n{n}" / f"seed{seed}",
            base / "finetune" / C.FT_EXP_NAME / C.FT_VARIANT / f"n{n}" / f"seed{seed}"]


def pack_runs(runs_root, n: int, seed: int, smoke: bool) -> bytes | None:
    """tar.gz (paths relative to runs_root) of the run dirs of one N; None if there is nothing."""
    runs_root = Path(runs_root)
    dirs = [d for d in run_subdirs(runs_root, n, seed, smoke) if (runs_root / d).is_dir()]
    if not dirs:
        return None
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=3) as t:
        for d in dirs:
            for p in sorted((runs_root / d).rglob("*")):
                if p.is_file() and not p.name.endswith(".tmp"):
                    try:
                        t.add(p, arcname=str(p.relative_to(runs_root)), recursive=False)
                    except (FileNotFoundError, OSError):
                        pass                     # file replaced while packing: the next snapshot has it
    return buf.getvalue()


def unpack_runs(blob: bytes, runs_root) -> int:
    runs_root = Path(runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as t:
        members = t.getmembers()
        if hasattr(tarfile, "data_filter"):
            t.extractall(runs_root, filter="data")
        else:
            t.extractall(runs_root)
    return len(members)


def local_status(runs_root, n: int, seed: int, smoke: bool) -> dict:
    """Torch-free look at the run dirs of one N: {"pretrain": dir|None, "finetune": dir|None} (finished only;
    the fine-tuning must come from that pretrain run, all layers trainable)."""
    from .runs import list_runs, load_json, rel_to
    runs_root = Path(runs_root)
    pre_dir, ft_dir = (runs_root / d for d in run_subdirs(runs_root, n, seed, smoke))
    pre = list_runs(pre_dir, "seq*", statuses=("finished",), require=("summary.json", "model_state.pt"))
    out = {"pretrain": pre[0] if pre else None, "finetune": None}
    if pre:
        pre_rel = rel_to(pre[0], runs_root)
        for r in list_runs(ft_dir, "seq*", statuses=("finished",), require=("results_uba_test.json",)):
            c = load_json(r / "config.json") if (r / "config.json").exists() else {}
            if c.get("pretrained_run_dir") == pre_rel and not c.get("freeze_shared"):
                out["finetune"] = r
                break
    return out


def _versions() -> dict:
    import importlib
    out = {}
    for mod in list(WORKER_PACKAGES) + ["torch", "matplotlib", "ray"]:
        try:
            out[mod] = getattr(importlib.import_module(mod), "__version__", "?")
        except Exception:
            out[mod] = None
    return out


# =========================================================================== worker side
def probe_worker(shared_data_dir: str = DEFAULT_SHARED_DATA) -> dict:
    """What a GPU worker offers: host, GPU, libraries, shared data, disk, CPUs, memory."""
    import platform
    info = {"host": socket.gethostname(), "arch": platform.machine(), "python": platform.python_version(),
            "versions": _versions(), "shared_data": shared_data_dir if data_complete(shared_data_dir) else None,
            "shared_datasets_listing": sorted(os.listdir("/shared/datasets"))[:50] if os.path.isdir("/shared/datasets") else None,
            "tmp_free_gb": round(shutil.disk_usage("/tmp").free / 2**30, 1), "cpus": os.cpu_count(),
            "code_from": str(Path(__file__).resolve().parent)}
    try:
        info["shm_mb"] = round(shutil.disk_usage("/dev/shm").total / 2**20)
    except OSError:
        info["shm_mb"] = None
    try:
        import psutil
        info["mem_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        pass
    try:
        import torch
        info["cuda"] = torch.cuda.is_available()
        if info["cuda"]:
            cap = torch.cuda.get_device_capability(0)
            info["gpu"] = f"{torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]})"
            x = torch.ones(1024, 1024, device="cuda")
            info["cuda_test"] = float((x @ x).sum().item()) == 1024.0 ** 3
    except Exception as e:  # report, do not fail the probe
        info["cuda_error"] = f"{type(e).__name__}: {e}"
    return info


class NTrainer:
    """Ray actor (created with num_gpus=1, max_concurrency=2): pretraining + fine-tuning for one N.
    ``run`` does the work; ``snapshot`` may be called concurrently by the notebook to back up progress."""

    def __init__(self, n: int, seed: int = 42, smoke: bool = False, compute: dict | None = None,
                 telemetry: dict | None = None, work_root: str = "/tmp/lstm_work"):
        user = os.environ.get("JUPYTERHUB_USER") or "user"
        self.n, self.seed, self.smoke = int(n), int(seed), bool(smoke)
        # a fresh dir per actor: worker /tmp outlives actors, and old runs there must never be taken for
        # results of this launch - the notebook's backup (``restore``) is the only source of earlier state
        self.work = Path(work_root) / user / f"n{self.n}_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
        self.runs_root = self.work / "runs"
        self.compute = dict(compute or {"device": "auto", "num_workers": "auto", "amp": "none"})
        self.telemetry = dict(telemetry or {"backends": ["file"], "project": "lstm-transfer", "domain": "hydrology"})
        self.phase, self.error, self.started = "created", None, time.time()
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- info
    def node(self) -> dict:
        import ray
        info = {"host": socket.gethostname(), "node_id": ray.get_runtime_context().get_node_id()}
        try:
            import torch
            info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA"
        except Exception as e:
            info["gpu"] = f"torch error: {e}"
        return info

    # ---------------------------------------------------------------- data
    def _data_root(self, shared_dir, archive_refs, archive_sha) -> Path:
        if shared_dir and data_complete(shared_dir):
            return Path(shared_dir)
        if not archive_refs:
            raise FileNotFoundError(f"no data on the worker: {shared_dir} is incomplete and no archive was sent")
        dest = Path("/tmp/lstm_data") / (archive_sha or "archive")[:16]
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(str(dest) + ".lock", "w") as lk:      # several actors on one node: unpack once
            fcntl.flock(lk, fcntl.LOCK_EX)
            if not (dest / ".complete").exists():
                import ray
                self.phase = "unpacking data"
                if dest.exists():
                    shutil.rmtree(dest)
                extract_archive(ray.get(archive_refs[0]), dest)
                (dest / ".complete").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        return dest

    def _settings(self, data_root):
        import yaml
        from .settings import load_settings
        self.work.mkdir(parents=True, exist_ok=True)
        fp = self.work / "settings.yaml"
        fp.write_text(yaml.safe_dump({"paths": {"data_root": str(data_root), "runs_root": str(self.runs_root)},
                                      "compute": self.compute, "telemetry": self.telemetry}))
        return load_settings(fp)

    # ---------------------------------------------------------------- work
    def run(self, shared_dir=None, archive_refs=None, archive_sha=None, restore: bytes | None = None,
            stages=("pretrain", "finetune")) -> dict:
        try:
            if restore:
                self.phase = "restoring backup"
                unpack_runs(restore, self.runs_root)
            data_root = self._data_root(shared_dir, archive_refs, archive_sha)
            settings = self._settings(data_root)
            from . import pipelines as PL
            out = {"n": self.n, "host": socket.gethostname(), "data_root": str(data_root)}
            pre = PL.find_pretrain_runs(settings, self.smoke, self.n, self.seed)
            if "pretrain" in stages and not pre:
                self.phase = "pretrain"
                cfg = C.PretrainConfig.create(smoke=self.smoke, n_basins=self.n, seed=self.seed, sample_seed=self.seed)
                PL.run_pretrain(cfg, settings, resume="auto")
                pre = PL.find_pretrain_runs(settings, self.smoke, self.n, self.seed)
            if pre:
                out["pretrain_run"] = str(pre[0].relative_to(self.runs_root))
                out["pretrain_summary"] = json.loads((pre[0] / "summary.json").read_text())
            if "finetune" in stages and pre:
                ft = PL.find_finetune_for(settings, pre[0], self.smoke, self.seed)
                if ft is None:
                    self.phase = "finetune"
                    PL.run_finetune(C.FinetuneConfig.create(smoke=self.smoke, seed=self.seed), settings,
                                    pretrained_run=pre[0])
                    ft = PL.find_finetune_for(settings, pre[0], self.smoke, self.seed)
                if ft is not None:
                    out["finetune_run"] = str(ft.relative_to(self.runs_root))
                    out["finetune_results"] = json.loads((ft / "results_uba_test.json").read_text())
            self.phase = "done"
            out["seconds"] = round(time.time() - self.started)
            return out
        except BaseException as e:
            self.phase, self.error = "failed", f"{type(e).__name__}: {e}\n{traceback.format_exc()[-3000:]}"
            raise

    # ---------------------------------------------------------------- progress / backup
    def _progress(self) -> dict:
        """Phase + per stage the history rows of the newest run (epoch, losses, val NSE) + peak GPU memory."""
        p = {"phase": self.phase, "host": socket.gethostname(), "elapsed": round(time.time() - self.started)}
        for kind, d in zip(("pretrain", "finetune"), run_subdirs(self.runs_root, self.n, self.seed, self.smoke)):
            hs = sorted((self.runs_root / d).glob("seq*/history.json"), key=lambda f: f.stat().st_mtime)
            if hs:
                try:
                    rows = json.loads(hs[-1].read_text())
                except (ValueError, OSError):
                    rows = []
                p[kind + "_rows"] = [{k: r.get(k) for k in HISTORY_KEYS} for r in rows]
                if rows:
                    p[kind] = p[kind + "_rows"][-1]
        torch = sys.modules.get("torch")      # never import here: run() may be importing it in the other thread
        try:
            if torch is not None and torch.cuda.is_initialized():
                p["gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
        except Exception:
            pass
        return p

    def cleanup(self) -> bool:
        """Remove this actor's work dir (called by the notebook after the final files were saved)."""
        shutil.rmtree(self.work, ignore_errors=True)
        return True

    def snapshot(self, with_files: bool = True) -> dict:
        snap = {"progress": self._progress(), "error": self.error}
        if with_files:
            with self._lock:
                snap["blob"] = pack_runs(self.runs_root, self.n, self.seed, self.smoke)
        return snap


# =========================================================================== notebook side
def connect(address: str = DEFAULT_ADDRESS, code_dirs=(), env_vars=None, log=print, **kw):
    """Explicit Ray connection (Ray Client for ray://...; never ``ray.init()`` without an address, never a
    local fallback cluster in the notebook pod). An existing connection of this kernel is closed first
    (DGX guide: shutdown before connecting again) - that also ships freshly written code.

    ``code_dirs``: the project's package directories. Ray accepts local directories in
    ``runtime_env.py_modules`` only at the job level, i.e. here in ``ray.init`` - every task and actor of
    this session then imports the same code on the workers. ``env_vars`` go to every worker process."""
    import ray
    if not address:
        raise ValueError("Ray address is required (e.g. ray://dgx-ray-pytorch-head-svc.dgx-ray-test.svc:10001)")
    if ray.is_initialized():
        log("this kernel was already connected to Ray: ray.shutdown() and connecting again")
        ray.shutdown()
    if address.startswith("ray://"):
        host, port = address[len("ray://"):].rsplit(":", 1)
        try:
            with socket.create_connection((host, int(port)), timeout=10):
                pass
        except OSError as e:
            raise ConnectionError(f"Ray Client {host}:{port} is not reachable ({e}). Check the address and the "
                                  "network policy (port 10001); report the error, Python and Ray versions to the admin") from e
        os.environ["RAY_ADDRESS"] = address
    env = {"TQDM_DISABLE": "1", "PYTHONUNBUFFERED": "1", **(env_vars or {})}
    if os.environ.get("JUPYTERHUB_USER"):
        env.setdefault("JUPYTERHUB_USER", os.environ["JUPYTERHUB_USER"])
    runtime_env = {"env_vars": env}
    if code_dirs:
        runtime_env["py_modules"] = [str(Path(d).resolve()) for d in code_dirs]
    ray.init(address=address, runtime_env=runtime_env, **kw)
    return ray


def resources() -> dict:
    """Total and currently free CPU/GPU (changes all the time; checking reserves nothing)."""
    import ray
    tot, free = ray.cluster_resources(), ray.available_resources()
    return {k: {"total": tot.get(k, 0), "free": free.get(k, 0)} for k in ("CPU", "GPU")}


def probe(shared_dir: str = DEFAULT_SHARED_DATA, gpu="auto", timeout: float = 180) -> dict:
    """Run probe_worker on the cluster. ``gpu="auto"``: on a GPU only if one is free right now (otherwise a
    CPU-only probe: libraries, data, disk; CUDA is then checked when training starts). No retries; on timeout
    the task is cancelled."""
    import ray
    if gpu == "auto":
        gpu = ray.available_resources().get("GPU", 0) >= 1
    f = ray.remote(num_gpus=1 if gpu else 0, num_cpus=1, max_retries=0)(probe_worker)
    ref = f.remote(shared_dir)
    try:
        info = ray.get(ref, timeout=timeout)
    except ray.exceptions.GetTimeoutError:
        ray.cancel(ref)
        raise TimeoutError(f"the probe task did not finish in {timeout:.0f} s (cluster busy?) - cancelled") from None
    info["gpu_checked"] = bool(gpu)
    return info


def cluster_overview() -> list[dict]:
    """Alive Ray nodes with their logical resources (what the scheduler will hand out)."""
    import ray
    rows = []
    for nd in ray.nodes():
        if not nd.get("Alive"):
            continue
        r = nd.get("Resources", {})
        rows.append({"node_ip": nd.get("NodeManagerAddress"), "host": nd.get("NodeManagerHostname"),
                     "head": "node:__internal_head__" in r, "CPU": r.get("CPU", 0), "GPU": r.get("GPU", 0),
                     "memory_gb": round(r.get("memory", 0) / 2**30, 1),
                     "object_store_gb": round(r.get("object_store_memory", 0) / 2**30, 1)})
    return sorted(rows, key=lambda x: (not x["head"], x["host"] or ""))


def auto_num_cpus(nodes: list[dict], cap: int = 4) -> int:
    """CPUs per training actor: as many as every non-head GPU node can give (<= cap). The head pod is
    small (2 CPUs, 8 GiB): asking for more CPUs than it has keeps big trainings off it."""
    workers = [nd["CPU"] for nd in nodes if nd["GPU"] >= 1 and not nd["head"]]
    pool = workers or [nd["CPU"] for nd in nodes if nd["GPU"] >= 1]
    return max(1, min([cap] + [int(c) for c in pool])) if pool else 1


def missing_worker_packages(info: dict) -> list[str]:
    return [pip for mod, pip in WORKER_PACKAGES.items() if not info.get("versions", {}).get(mod)]


def _fmt_progress(n, p) -> str:
    parts = [f"N={n:<5}", f"{p.get('phase', '?'):<15}", p.get("host", "")]
    for kind in ("pretrain", "finetune"):
        r = p.get(kind)
        if r and r.get("epoch"):
            nse = r.get("val_nse_median")
            parts.append(f"{kind} ep {r['epoch']}: train {r['train_loss']:.4f}, val {r.get('val_loss', float('nan')):.4f}"
                         + (f", NSE {nse:.3f}" if isinstance(nse, (int, float)) else ""))
    if p.get("gpu_mb"):
        parts.append(f"GPU peak {p['gpu_mb']:.1f} MiB")
    parts.append(f"{p.get('elapsed', 0) / 60:.0f} min")
    return " | ".join(parts)


def _new_epochs(progress, seen):
    """Yield each completed epoch once, even if several finished between polls."""
    for stage in ("pretrain", "finetune"):
        for row in progress.get(stage + "_rows", []):
            if row["epoch"] > seen.get(stage, 0):
                seen[stage] = row["epoch"]
                yield {"phase": stage, "host": progress["host"], "elapsed": progress["elapsed"],
                       stage: row, "gpu_mb": row.get("gpu_mb") if row.get("gpu_mb") is not None else progress.get("gpu_mb")}


class TrackMonitor:
    """Feeds the lab's JupyterLab statistics (``dgx_monitor.track``, see standalone/reference/Monitoring.md)
    from the notebook: one tracked run per N and stage ("LSTMStreamflow pretrain N=300", "... finetune UBA
    N=300"), ``run.log(epoch, loss=..., val_loss=..., val_nse=..., gpu_mb=...)`` for every new epoch reported
    by the worker. Monitoring problems never stop the training: they are reported once and switched off."""

    STAGES = ("pretrain", "finetune")

    def __init__(self, track, log=print, model="LSTMStreamflow"):
        self.track, self.log, self.model = track, log, model
        self.open = {}            # (n, stage) -> (context manager, run)
        self.logged = {}          # (n, stage) -> last logged epoch
        self.extra_ok = True      # Fall back to documented loss, lr and gpu_mb
        self.broken = False

    def _fail(self, e):
        if not self.broken:
            self.log(f"dgx_monitor: {type(e).__name__}: {e} - JupyterLab statistics switched off, training goes on")
        self.broken = True

    def _close(self, key, exc=None):
        cm, _ = self.open.pop(key, (None, None))
        if cm is not None:
            try:
                cm.__exit__(type(exc) if exc else None, exc, None)
            except Exception as e:
                self._fail(e)

    def update(self, n, progress: dict):
        if self.broken:
            return
        try:
            for stage in self.STAGES:
                rows = progress.get(stage + "_rows") or []
                key = (n, stage)
                new = [r for r in rows if (r.get("epoch") or 0) > self.logged.get(key, 0)]
                if not new:
                    continue
                if stage == "finetune":
                    self._close((n, "pretrain"))
                if key not in self.open:
                    name = f"{self.model} {'pretrain' if stage == 'pretrain' else 'finetune UBA'} N={n}"
                    cm = self.track(name, kind="train")
                    self.open[key] = (cm, cm.__enter__())
                run = self.open[key][1]
                for r in new:
                    kw = {"loss": r.get("train_loss"), "lr": r.get("lr"),
                          "gpu_mb": r.get("gpu_mb") if r.get("gpu_mb") is not None else progress.get("gpu_mb")}
                    kw = {k: v for k, v in kw.items() if isinstance(v, (int, float)) and math.isfinite(v)}
                    full = {**kw, "val_loss": r.get("val_loss"), "val_nse": r.get("val_nse_median")}
                    full = {k: v for k, v in full.items() if isinstance(v, (int, float)) and math.isfinite(v)}
                    if self.extra_ok:
                        try:
                            run.log(r["epoch"], **full)
                        except TypeError:
                            self.extra_ok = False
                    if not self.extra_ok:
                        run.log(r["epoch"], **kw)
                    self.logged[key] = r["epoch"]
        except Exception as e:
            self._fail(e)

    def finish(self, n, exc=None):
        for stage in self.STAGES:
            self._close((n, stage), exc)

    def finish_all(self, exc=None):
        for n, _ in list(self.open):
            self.finish(n, exc)


def launch(n_list, *, results_dir, smoke=False, seed=42, shared_dir=DEFAULT_SHARED_DATA,
           archive=None, max_parallel=6, backup_every=180, progress_every=30, poll=10, compute=None,
           telemetry=None, pip=None, num_cpus="auto", skip_finished=True, stages=("pretrain", "finetune"),
           monitor: TrackMonitor | None = None, log=print) -> dict:
    """Train every N in ``n_list`` on its own GPU actor (at most ``max_parallel`` at once). Every
    ``progress_every`` s the notebook asks each actor for its progress (printed when an epoch ends, passed to
    ``monitor``), every ``backup_every`` s and when an N finishes it copies the run dirs into ``results_dir``.
    Returns {n: result | {"error": ...}}.

    Call ``connect(..., code_dirs=...)`` first: it ships the project code to the workers.
    ``archive``: path to cluster_data.tar - sent once through the object store when the workers have no
    complete copy in ``shared_dir``. ``pip``: packages missing on the workers (runtime_env pip)."""
    import ray
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    queue, active, results = [], {}, {}
    for n in n_list:
        st = local_status(results_dir, n, seed, smoke)
        if skip_finished and st["pretrain"] and (st["finetune"] or "finetune" not in stages):
            log(f"N={n}: already finished in {results_dir} (skip)")
            results[n] = {"n": n, "skipped": True, "pretrain_run": str(st["pretrain"].relative_to(results_dir)),
                          "finetune_run": str(st["finetune"].relative_to(results_dir)) if st["finetune"] else None}
        else:
            queue.append(n)
    if not queue:
        return results

    if num_cpus == "auto":
        num_cpus = auto_num_cpus(cluster_overview())
    res = resources()
    log(f"each N: 1 GPU + {num_cpus} CPU; at most {max_parallel} N at once | cluster now: "
        f"GPU {res['GPU']['free']:g} free of {res['GPU']['total']:g}, CPU {res['CPU']['free']:g} free of {res['CPU']['total']:g}")
    if res["GPU"]["free"] < min(len(queue), max_parallel):
        log("  (fewer free GPUs than N to start: the rest waits in the Ray queue until a GPU is released)")
    opts = {"num_gpus": 1, "num_cpus": num_cpus, "max_concurrency": 2, "max_restarts": 0}
    if pip:                       # merged with the job-level runtime_env (code + env vars) from connect()
        opts["runtime_env"] = {"pip": list(pip)}
    Trainer = ray.remote(NTrainer).options(**opts)

    archive_refs, archive_sha = None, None
    if archive is not None:
        archive_sha = sha256_file(archive)
        log(f"uploading {Path(archive).name} ({Path(archive).stat().st_size / 2**20:.0f} MB) to the Ray object store ...")
        archive_refs = [ray.put(Path(archive).read_bytes())]

    def save(n, blob, final=False):
        if blob:
            k = unpack_runs(blob, results_dir)
            if final:
                log(f"N={n}: saved {k} files -> {results_dir}")

    def start(n):
        restore = pack_runs(results_dir, n, seed, smoke)
        actor = Trainer.remote(n, seed, smoke, compute, telemetry)
        ref = actor.run.remote(shared_dir, archive_refs, archive_sha, restore, tuple(stages))
        now = time.time()
        active[n] = {"actor": actor, "ref": ref, "node": actor.node.remote(), "backup": now, "progress": now,
                     "shown": False, "epochs": {}}
        log(f"N={n}: submitted{' (resuming from backup)' if restore else ''} - waiting for a free GPU ...")

    def _cleanup(actor):
        try:
            ray.get(actor.cleanup.remote(), timeout=60)
        except Exception:
            pass

    def follow(n, a, with_files):
        snap = ray.get(a["actor"].snapshot.remote(with_files), timeout=300 if with_files else 60)
        p = snap["progress"]
        if monitor is not None:
            monitor.update(n, p)
        for epoch in _new_epochs(p, a["epochs"]):
            log(_fmt_progress(n, epoch))
        return snap

    try:
        while queue or active:
            while queue and len(active) < max_parallel:
                start(queue.pop(0))
            refs = [a["ref"] for a in active.values()]
            done, _ = ray.wait(refs, num_returns=1, timeout=min(poll, progress_every))
            for n, a in list(active.items()):
                if not a["shown"]:
                    ready, _ = ray.wait([a["node"]], timeout=0)
                    if ready:
                        info = ray.get(a["node"])
                        log(f"N={n}: running on {info['host']} ({info['gpu']})")
                        a["shown"] = True
                if a["ref"] in done:
                    err = None
                    try:
                        res_n = ray.get(a["ref"])
                        results[n] = res_n
                    except Exception as e:
                        err = e
                        results[n] = {"error": f"{type(e).__name__}: {e}"}
                        log(f"N={n}: FAILED - {type(e).__name__}: {str(e)[:2000]}")
                    try:
                        save(n, follow(n, a, True).get("blob"), final=True)
                    except Exception as e:
                        log(f"N={n}: could not fetch the final files ({e}); last backup stays in {results_dir}")
                    if err is None:
                        pre_nse = (res_n.get("pretrain_summary", {}).get("nse_median_per_lead") or [float("nan")])[0]
                        ft_nse = res_n.get("finetune_results", {}).get("test", {}).get("finetuned", {}).get(
                            "stream_nse_lead1", float("nan"))
                        log(f"N={n}: DONE in {res_n.get('seconds', 0) / 60:.0f} min | pretrain-test median NSE lead1 "
                            f"{pre_nse:.3f} | UBA-test NSE lead1 {ft_nse:.3f}")
                    if monitor is not None:
                        monitor.finish(n, err)
                    _cleanup(a["actor"])
                    ray.kill(a["actor"])                 # release the GPU at once
                    del active[n]
                elif a["shown"]:
                    now = time.time()
                    want_files = now - a["backup"] >= backup_every
                    if want_files or now - a["progress"] >= progress_every:
                        try:
                            snap = follow(n, a, want_files)
                            if want_files:
                                save(n, snap.get("blob"))
                                a["backup"] = now
                        except Exception as e:
                            log(f"N={n}: progress/backup request failed ({type(e).__name__}: {e}); training continues")
                            if want_files:
                                a["backup"] = now
                        a["progress"] = now
    except BaseException as e:
        if monitor is not None:
            monitor.finish_all(e)
        raise
    finally:
        for n, a in active.items():                  # interrupted (Ctrl-C / stop button / error)
            try:
                save(n, ray.get(a["actor"].snapshot.remote(True), timeout=60).get("blob"))
                log(f"N={n}: interrupted - last state saved to {results_dir}; run again to resume")
                _cleanup(a["actor"])
            except Exception:
                pass
            try:
                ray.kill(a["actor"])                 # release the GPU
            except Exception:
                pass
    return results
