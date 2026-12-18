"""Pretraining / fine-tuning steps shared by the notebooks (cell by cell) and the CLI (all at once).

Pretraining:  start_pretrain -> load_pretrain_data -> prepare_pretrain -> train_pretrain -> evaluate_pretrain
Fine-tuning:  start_finetune -> load_uba -> prepare_finetune -> zero_shot / train_finetune -> evaluate_finetune
(``run_pretrain`` / ``run_finetune`` chain them).
"""
from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import constants as C
from . import data as D
from . import prepare as P
from .dataset import StreamflowDataset, batch_bytes
from .losses import NSEStarLoss
from .model import LSTMStreamflow, count_params
from .compare import pretrain_tables  # noqa: F401  (re-export: notebooks call PL.pretrain_tables)
from .resources import auto_num_workers, fmt_bytes, gpu_memory, process_peak
from .runs import (CHECKPOINT, find_resumable, load_json, pretrain_parent, read_status, rel_to,
                   new_run_dir, resolve_run, save_json, setup_logging, write_status)
from .scaling import compute_basin_std, fit_scalers_large
from .settings import Settings, load_settings
from .training import evaluate_per_basin, fit, make_inverse, predict, resolve_device, set_all_seeds

log = logging.getLogger("lstm_transfer_cluster_test.pipeline")

REFERENCE_ARTIFACTS = ["model_state.pt", "scalers.pkl", "config.json", "feature_static_config.json",
                       "basin_std.json", "basin_payload.json"]
_RESUME_KEYS = ["n_basins", "seed", "sample_seed", "seq_len", "horizon", "hidden", "num_layers", "dropout",
                "batch", "lr", "features", "static", "target", "regions", "smoke", "max_steps_per_epoch"]


def reserve_holdout(eligible, regions, frac, mn, mx, seed):
    """Reference Cell 6 (with frac=0 everything goes to pretraining)."""
    rng = np.random.default_rng(seed); pre, hold = [], []
    for r in regions:
        rb = sorted([b for b in eligible if b.startswith(r + "_")])
        if not rb:
            continue
        n = int(np.round(frac * len(rb))); n = min(max(mn, n), mx) if frac > 0 else 0
        n = max(0, min(n, len(rb) - 1))
        sh = rb.copy(); rng.shuffle(sh)
        hold += sorted(sh[:n]); pre += sorted(sh[n:])
    return sorted(pre), sorted(hold)


# =========================================================================== pretraining
@dataclass
class PretrainSession:
    cfg: C.PretrainConfig
    settings: Settings
    prepared_dir: Path
    run_dir: Path
    device: torch.device
    resumed: bool
    pretrain_basins: list
    basin_payload: dict
    run_id: str = ""
    frames: dict = field(default_factory=dict)
    static_df: pd.DataFrame | None = None
    scalers: tuple | None = None
    basin_std: dict | None = None
    datasets: dict = field(default_factory=dict)
    model: torch.nn.Module | None = None
    hist: dict | None = None
    results: dict | None = None
    per_basin: pd.DataFrame | None = None
    num_workers: int = 0

    @property
    def run_rel(self) -> str:
        return rel_to(self.run_dir, self.settings.runs_root)


def _resolve_runtime(cfg, settings):
    if cfg.amp is None:
        cfg.amp = settings.amp
    if cfg.num_workers is None:
        cfg.num_workers = settings.num_workers


def start_pretrain(cfg: C.PretrainConfig, settings: Settings | None = None, resume=False) -> PretrainSession:
    """Pick the basins (nested sample N), create or re-open the run dir, set up logging and seeds.
    ``resume``: False = new run; True = newest unfinished run with the same N/seed/seq/hidden;
    "auto" = like True if there is such a run, otherwise a new run (batch jobs);
    a path (absolute or relative to RUNS_ROOT) = that run."""
    settings = settings or load_settings()
    _resolve_runtime(cfg, settings)
    prepared_dir = P.default_prepared_dir(settings.prepared_root)
    if not (prepared_dir / P.DYNAMIC_FILE).exists():
        raise FileNotFoundError(f"No prepared data in {prepared_dir}. Run notebooks/01_prepare_data.ipynb "
                                f"or scripts/prepare.py first (or sync it to this machine).")
    eligible = P.load_sample(prepared_dir, cfg.n_basins, cfg.sample_seed)
    pretrain_basins, holdout = reserve_holdout(eligible, cfg.regions, cfg.holdout_frac, cfg.holdout_min,
                                               cfg.holdout_max, cfg.holdout_seed)
    payload = {
        "exp": cfg.exp_name, "variant": cfg.variant, "seed": cfg.seed,
        "pretrain_regions": cfg.regions, "region_splits": C.json_splits(cfg.region_splits),
        "pretrain_basins": pretrain_basins, "finetune_holdout_basins": holdout,
        "n_basins": cfg.n_basins, "sample_seed": cfg.sample_seed,
        "prepared_dir": prepared_dir.name, "filter_seq_len": C.FILTER_SEQ_LEN, "filter_horizon": C.FILTER_HORIZON,
    }
    parent = pretrain_parent(settings.runs_root, cfg.smoke, cfg.exp_name, cfg.variant, cfg.n_basins, cfg.seed)
    prefix = f"seq{cfg.seq_len}_hid{cfg.hidden}_"
    resumed = False
    if resume == "auto":                       # resume if there is something to resume, else a new run
        resume = True if find_resumable(parent, prefix) is not None else False
    if resume is True:
        run_dir = find_resumable(parent, prefix)
        if run_dir is None:
            raise FileNotFoundError(f"RESUME=True, but there is no unfinished run with a checkpoint in {parent}. "
                                    "Set RESUME=False to start a new run, or give the run path.")
        resumed = True
    elif resume:
        run_dir = resolve_run(resume, settings.runs_root)
        if not (run_dir / CHECKPOINT).exists():
            raise FileNotFoundError(f"no {CHECKPOINT} in {run_dir}")
        resumed = True
    else:
        run_dir = new_run_dir(parent, prefix)

    if resumed:
        saved = load_json(run_dir / "run_config.json")
        mine = cfg.to_dict()
        diff = {k: (saved.get(k), mine.get(k)) for k in _RESUME_KEYS if saved.get(k) != mine.get(k)}
        if diff:
            raise ValueError(f"cannot resume {run_dir}: config differs {diff}")
    setup_logging(run_dir)
    run_info = load_json(run_dir / "run_info.json") if (run_dir / "run_info.json").exists() else {}
    run_id = run_info.get("run_id") or f"{settings.telemetry.get('project', 'lstm')}-pre-n{cfg.n_basins}-s{cfg.seed}-{run_dir.name.split('_', 2)[-1]}"
    save_json({"run_id": run_id, "run_dir": str(run_dir), "stage": "pretrain"}, run_dir / "run_info.json")
    save_json(cfg.to_dict(), run_dir / "run_config.json")
    save_json(payload, run_dir / "basin_payload.json")
    write_status(run_dir, "running", stage="start", resumed=resumed)
    device = resolve_device(settings.device)
    set_all_seeds(cfg.seed)

    log.info("RUN: %s%s", run_dir, "  (RESUME)" if resumed else "")
    log.info("pretrain basins %d | holdout %d | N=%d sample_seed=%d | %s", len(pretrain_basins), len(holdout),
             cfg.n_basins, cfg.sample_seed, P.region_counts(pretrain_basins))
    if cfg.smoke:
        log.info("SMOKE_TEST: N=%d, %d epochs, MAX_STEPS_PER_EPOCH=%s, batch %d - only checks the pipeline",
                 cfg.n_basins, cfg.epochs, cfg.max_steps_per_epoch, cfg.batch)
    return PretrainSession(cfg=cfg, settings=settings, prepared_dir=prepared_dir, run_dir=run_dir, device=device,
                           resumed=resumed, pretrain_basins=pretrain_basins, basin_payload=payload, run_id=run_id)


def load_pretrain_data(sess: PretrainSession) -> pd.DataFrame:
    """Read the sampled basins from Parquet (filtered by basin_id) and split them per region."""
    cfg = sess.cfg
    df = D.read_dynamic(sess.prepared_dir, sess.pretrain_basins)
    sess.static_df = D.read_static(sess.prepared_dir, sess.pretrain_basins, cfg.static)
    log.info("loaded basins=%d rows=%d (rows inside the split periods)", df["basin_id"].nunique(), len(df))
    sess.frames = D.split_frames(df, cfg.region_splits)
    del df
    f = sess.frames
    log.info("rows train=%d val=%d test=%d", len(f["train"]), len(f["val"]), len(f["test"]))
    return D.split_summary(f)


def prepare_pretrain(sess: PretrainSession):
    """Scalers + basin_std on the train split (re-loaded on resume), datasets, reference artifacts."""
    cfg, rd = sess.cfg, sess.run_dir
    if sess.resumed and (rd / "scalers.pkl").exists():
        with open(rd / "scalers.pkl", "rb") as f:
            sess.scalers = pickle.load(f)
        sess.basin_std = load_json(rd / "basin_std.json")["basin_std"]
        log.info("scalers and basin_std re-loaded from the run dir")
    else:
        sess.scalers = fit_scalers_large(sess.frames["train"], sess.static_df, cfg.features, cfg.static, cfg.target,
                                         cfg.x_scaler, cfg.static_scaler, cfg.y_scaler, cfg.y_transform)
        sess.basin_std, _ = compute_basin_std(sess.frames["train"], cfg.target, eps=cfg.nse_eps, y_tr=cfg.y_transform)
        with open(rd / "scalers.pkl", "wb") as f:
            pickle.dump(sess.scalers, f)
        save_json({"eps": cfg.nse_eps, "basin_std": sess.basin_std}, rd / "basin_std.json")
        save_json(D.data_ranges(sess.frames["train"], sess.static_df, cfg.features, cfg.target, cfg.static),
                  rd / "data_ranges.json")
    save_json({**cfg.reference_cfg(), "n_basins": cfg.n_basins, "sample_seed": cfg.sample_seed,
               "smoke": cfg.smoke, "max_steps_per_epoch": cfg.max_steps_per_epoch, "amp": cfg.amp},
              rd / "config.json")
    save_json({"features": cfg.features, "static": cfg.static, "target": cfg.target,
               "seq_len": cfg.seq_len, "horizon": cfg.horizon, "y_transform": cfg.y_transform,
               "input_size": len(cfg.features) + len(cfg.static)}, rd / "feature_static_config.json")
    sX, sS, sY = sess.scalers
    for nm in ("train", "val"):
        sess.datasets[nm] = StreamflowDataset(sess.frames[nm], cfg.features, cfg.target, cfg.static, cfg.seq_len,
                                              cfg.horizon, sX, sS, sY, cfg.y_transform, static_df=sess.static_df)
    tr = sess.datasets["train"]
    sess.num_workers = auto_num_workers(cfg.num_workers, batch_bytes(tr, cfg.batch))
    log.info("datasets: train %d windows, val %d windows, input_size %d, %s in memory | DataLoader workers %d",
             len(tr), len(sess.datasets["val"]), tr.input_size, fmt_bytes(tr.nbytes + sess.datasets["val"].nbytes),
             sess.num_workers)


def build_model(cfg_like, device) -> LSTMStreamflow:
    return LSTMStreamflow(len(cfg_like.features) + len(cfg_like.static), cfg_like.hidden, cfg_like.num_layers,
                          cfg_like.horizon, cfg_like.dropout).to(device)


def train_pretrain(sess: PretrainSession, reporter=None) -> dict:
    cfg, rd = sess.cfg, sess.run_dir
    set_all_seeds(cfg.seed)                       # model init exactly like the reference (seed -> init)
    model = build_model(cfg, sess.device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss = NSEStarLoss(sess.datasets["train"].basin_ids, sess.basin_std, cfg.nse_eps)
    if sess.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    write_status(rd, "running", stage="train")
    hist = fit(model, opt, sess.datasets["train"], sess.datasets["val"], loss,
               epochs=cfg.epochs, patience=cfg.patience, batch=cfg.batch, seed=cfg.seed, device=sess.device,
               run_dir=rd, resume=sess.resumed, max_steps_per_epoch=cfg.max_steps_per_epoch,
               max_val_steps=cfg.max_val_steps, amp=cfg.amp, num_workers=sess.num_workers,
               reporter=reporter, y_inverse=make_inverse(sess.scalers[2], cfg.y_transform),
               extra_ckpt={"run_id": sess.run_id})
    torch.save(model.state_dict(), rd / "model_state.pt")
    sess.model, sess.hist = model, hist
    save_json({**process_peak(), **gpu_memory()}, rd / "resources_train.json")
    write_status(rd, "trained", stage="train", best_epoch=hist["best_epoch"], best_val=hist["best_val"])
    log.info("saved model + scalers + configs -> %s", rd)
    return hist


def evaluate_pretrain(sess: PretrainSession, batch: int = 4096) -> dict:
    """Test years of every pretraining basin -> results_pretrain_basins_testyears.json (reference format),
    test_metrics_per_basin.csv, summary.json."""
    cfg, rd = sess.cfg, sess.run_dir
    if sess.model is None:
        sess.model = build_model(cfg, sess.device)
        sess.model.load_state_dict(torch.load(rd / "model_state.pt", map_location=sess.device))
    if sess.hist is None:
        sess.hist = _hist_from_files(rd)
    sX, sS, sY = sess.scalers
    test = sess.frames["test"]
    ds = StreamflowDataset(test, cfg.features, cfg.target, cfg.static, cfg.seq_len, cfg.horizon, sX, sS, sY,
                           cfg.y_transform, static_df=sess.static_df, allow_empty=True)
    pred, obs, bidx, _ = predict(sess.model, ds, sess.device, batch=batch, num_workers=0, sY=sY,
                                 y_transform=cfg.y_transform, amp=cfg.amp, desc="eval test")
    results = evaluate_per_basin(ds, pred, obs, bidx, expected_basins=sess.pretrain_basins,
                                 basins_with_rows=set(test["basin_id"].astype(str).unique()))
    results = {b: results[b] for b in sess.pretrain_basins}
    save_json({"history": sess.hist, "test_results": results, "counts": {"n_basins": len(sess.pretrain_basins)}},
              rd / "results_pretrain_basins_testyears.json")
    rows = [{"basin_id": b, "region": b.split("_")[0], **r} for b, r in results.items()]
    per = pd.DataFrame(rows)
    per.to_csv(rd / "test_metrics_per_basin.csv", index=False)
    sess.per_basin, sess.results = per, results
    summary = summarize_pretrain(per, cfg.horizon)
    summary.update({"n_basins": cfg.n_basins, "seed": cfg.seed, "sample_seed": cfg.sample_seed,
                    "smoke": cfg.smoke, "best_epoch": sess.hist.get("best_epoch"), "best_val": sess.hist.get("best_val"),
                    "epochs_run": sess.hist.get("epochs_run", len(sess.hist.get("train", []))),
                    "run_dir": sess.run_rel, "run_id": sess.run_id})
    save_json(summary, rd / "summary.json")
    save_json({**process_peak(), **gpu_memory()}, rd / "resources.json")
    write_status(rd, "finished", stage="evaluate")
    ok = per[per["status"] == "ok"]
    log.info("test: %d/%d basins ok | mean NSE lead1 %.3f | median NSE lead1 %.3f", len(ok), len(per),
             summary["nse_mean_per_lead"][0], summary["nse_median_per_lead"][0])
    return summary


def summarize_pretrain(per: pd.DataFrame, horizon: int) -> dict:
    ok = per[per["status"] == "ok"]
    leads = range(1, horizon + 1)
    out = {"n_ok": int(len(ok)), "n_total": int(len(per))}
    for m in ["nse", "kge", "lognse", "fhv", "flv"]:
        cols = [f"stream_{m}_lead{h}" for h in leads]
        if len(ok):
            out[f"{m}_mean_per_lead"] = [float(ok[c].mean()) for c in cols]
            out[f"{m}_median_per_lead"] = [float(ok[c].median()) for c in cols]
    if len(ok):
        g = ok.groupby("region")["stream_nse_lead1"]
        out["nse_mean_by_region_lead1"] = g.mean().round(4).to_dict()
        out["nse_median_by_region_lead1"] = g.median().round(4).to_dict()
        out["n_by_region"] = ok.groupby("region").size().to_dict()
    return out


def _hist_from_files(rd) -> dict:
    rows = load_json(Path(rd) / "history.json") if (Path(rd) / "history.json").exists() else []
    ck = Path(rd) / CHECKPOINT
    best_epoch, best_val = -1, float("nan")
    if ck.exists():
        c = torch.load(ck, map_location="cpu", weights_only=False)
        best_epoch, best_val = c.get("best_epoch", -1), float(c.get("best_val", float("nan")))
    return {"train": [r["train_loss"] for r in rows], "val": [r["val_loss"] for r in rows],
            "val_nse_median": [r.get("val_nse_median") for r in rows], "best_epoch": best_epoch,
            "best_val": best_val, "epochs_run": len(rows)}


def make_reporter(sess, backends=None):
    """Lab telemetry reporter for a pretrain or fine-tuning session (domain/project/backends from
    settings ``telemetry:`` + LAB_TELEMETRY_* env). The run_id comes from run_info.json, so a resumed
    run continues the same series on the dashboard. Use as ``with make_reporter(sess) as rep: train_...(sess, rep)``."""
    from lab_telemetry import TrainingReporter, load_config
    tcfg = load_config(dict(sess.settings.telemetry))
    if isinstance(sess, PretrainSession):
        stage, n, smoke = "pretrain", sess.cfg.n_basins, sess.cfg.smoke
    else:
        stage, n, smoke = "finetune", sess.n_pretrain_basins, sess.cfg.smoke
    return TrainingReporter(project=tcfg.get("project", "lstm-transfer"), domain=tcfg.get("domain", "hydrology"),
                            model_name="LSTMStreamflow", run_id=sess.run_id, total_epochs=sess.cfg.epochs,
                            primary_metric="nse", run_dir=sess.run_dir, config=tcfg, backends=backends,
                            extra_labels={"stage": stage, "n_basins": n, "smoke": str(bool(smoke)).lower()})


def run_pretrain(cfg: C.PretrainConfig, settings: Settings | None = None, resume=False, reporter_factory=make_reporter):
    sess = start_pretrain(cfg, settings, resume)
    load_pretrain_data(sess)
    prepare_pretrain(sess)
    reporter = reporter_factory(sess) if reporter_factory else None
    if reporter is not None:
        with reporter:
            train_pretrain(sess, reporter)
    else:
        train_pretrain(sess)
    evaluate_pretrain(sess)
    return sess


# =========================================================================== fine-tuning
from . import uba as U  # noqa: E402
from .runs import finetune_parent, list_runs  # noqa: E402


def find_pretrain_runs(settings: Settings, smoke: bool, n_basins=None, seed=None,
                       exp_name=C.EXP_NAME, variant=C.VARIANT, statuses=("finished",)) -> list[Path]:
    """Finished pretrain runs (newest first), optionally filtered by N and seed."""
    base = settings.runs_root / ("smoke" if smoke else "") / "pretrain" / exp_name / variant
    pattern = f"{'n' + str(n_basins) if n_basins else 'n*'}/{'seed' + str(seed) if seed is not None else 'seed*'}/seq*"
    runs = list_runs(base, pattern, statuses=statuses, require=REFERENCE_ARTIFACTS)
    return sorted(runs, key=lambda p: p.name, reverse=True)


@dataclass
class FinetuneSession:
    cfg: C.FinetuneConfig
    settings: Settings
    pre_run_dir: Path
    pre_cfg: dict
    fs_cfg: dict
    pre_payload: dict
    scalers: tuple
    pre_ranges: dict | None
    run_dir: Path
    device: torch.device
    run_id: str
    basin_id: str
    report: U.UbaReport | None = None
    files: dict = field(default_factory=dict)
    frames: dict = field(default_factory=dict)
    basin_std: dict | None = None
    datasets: dict = field(default_factory=dict)
    model: torch.nn.Module | None = None
    optimizer: torch.optim.Optimizer | None = None
    hist: dict | None = None
    zero_shot: dict | None = None
    results: dict | None = None
    predictions: pd.DataFrame | None = None

    @property
    def run_rel(self) -> str:
        return rel_to(self.run_dir, self.settings.runs_root)

    @property
    def n_pretrain_basins(self) -> int:
        return int(self.pre_payload.get("n_basins", len(self.pre_payload.get("pretrain_basins", []))))


def start_finetune(cfg: C.FinetuneConfig, settings: Settings | None = None, pretrained_run="latest",
                   n_basins=None, pretrain_seed=None, resume=False) -> FinetuneSession:
    """Load the pretrain-run artifacts (weights come later, strict=True) and create the FT run dir.
    ``pretrained_run``: "latest" (newest finished run, optionally for ``n_basins``/``pretrain_seed``) or a path."""
    settings = settings or load_settings()
    if cfg.amp is None:
        cfg.amp = settings.amp
    if pretrained_run in (None, "latest"):
        runs = find_pretrain_runs(settings, cfg.smoke, n_basins, pretrain_seed)
        if not runs:
            raise FileNotFoundError(f"no finished pretrain run (smoke={cfg.smoke}, N={n_basins}, seed={pretrain_seed}) "
                                    f"under {settings.runs_root}. Run 02_pretrain first or give PRETRAINED_RUN.")
        pre = runs[0]
    else:
        pre = resolve_run(pretrained_run, settings.runs_root)
    miss = [f for f in REFERENCE_ARTIFACTS if not (pre / f).exists()]
    if miss:
        raise FileNotFoundError(f"Missing in pretrain run {pre}: {miss}")
    pre_cfg = load_json(pre / "config.json")
    fs_cfg = load_json(pre / "feature_static_config.json")
    payload = load_json(pre / "basin_payload.json")
    with open(pre / "scalers.pkl", "rb") as f:
        scalers = pickle.load(f)                     # (sX, sS, sY) of the PRETRAIN run - never refit on UBA
    ranges = load_json(pre / "data_ranges.json") if (pre / "data_ranges.json").exists() else None

    n_pre = int(payload.get("n_basins", len(payload.get("pretrain_basins", []))))
    parent = finetune_parent(settings.runs_root, cfg.smoke, cfg.ft_exp_name, cfg.ft_variant, n_pre, cfg.seed)
    prefix = f"seq{fs_cfg['seq_len']}_hid{pre_cfg['hidden']}_"
    if resume is True:
        run_dir = find_resumable(parent, prefix)
        if run_dir is None:
            raise FileNotFoundError(f"RESUME=True, but no unfinished fine-tuning run in {parent}")
    elif resume:
        run_dir = resolve_run(resume, settings.runs_root)
    else:
        run_dir = new_run_dir(parent, prefix)
    setup_logging(run_dir)
    info = load_json(run_dir / "run_info.json") if (run_dir / "run_info.json").exists() else {}
    run_id = info.get("run_id") or f"{settings.telemetry.get('project', 'lstm')}-ft-n{n_pre}-s{cfg.seed}-{run_dir.name.split('_', 2)[-1]}"
    save_json({"run_id": run_id, "run_dir": str(run_dir), "stage": "finetune",
               "pretrained_run_dir": rel_to(pre, settings.runs_root)}, run_dir / "run_info.json")
    save_json(cfg.to_dict(), run_dir / "run_config.json")
    write_status(run_dir, "running", stage="start")
    device = resolve_device(settings.device)
    basin_id = settings.uba_basin_id or cfg.basin_id
    log.info("FT RUN: %s", run_dir)
    log.info("pretrained run: %s (N=%d, seed %s)", rel_to(pre, settings.runs_root), n_pre, payload.get("seed"))
    log.info("features expected by model: %s", fs_cfg["features"])
    log.info("statics expected by model : %s", fs_cfg["static"])
    log.info("SEQ_LEN=%s  HORIZON=%s  INPUT_SIZE=%s", fs_cfg["seq_len"], fs_cfg["horizon"], fs_cfg["input_size"])
    if cfg.smoke:
        log.info("SMOKE_TEST: %d epochs on the real UBA data - only checks the pipeline", cfg.epochs)
    return FinetuneSession(cfg=cfg, settings=settings, pre_run_dir=pre, pre_cfg=pre_cfg, fs_cfg=fs_cfg,
                           pre_payload=payload, scalers=scalers, pre_ranges=ranges, run_dir=run_dir, device=device,
                           run_id=run_id, basin_id=basin_id)


def load_uba(sess: FinetuneSession, raise_on_error: bool = True) -> U.UbaReport:
    """Read and check the UBA CSVs, then build the split frames and basin_std (reference Cells 7-8)."""
    cfg, fs = sess.cfg, sess.fs_cfg
    dyn, attrs, files = U.load_uba_csvs(sess.settings.uba_dir, sess.settings.uba_column_map)
    sess.files = files
    rep = U.validate_uba(dyn, attrs, fs["features"], fs["static"], fs["target"], cfg.split, cfg.exclude_years,
                         fs["seq_len"], fs["horizon"], batch=cfg.batch, pretrain_ranges=sess.pre_ranges, files=files)
    sess.report = rep
    save_json(rep.to_dict(), sess.run_dir / "uba_validation.json")
    if rep.errors and raise_on_error:
        write_status(sess.run_dir, "failed", stage="uba_validation", errors=rep.errors)
        rep.raise_if_errors()
    if rep.errors:
        return rep
    df = U.build_uba_frame(dyn, attrs, fs["features"], fs["static"], fs["target"], sess.basin_id, cfg.exclude_years)
    log.info("gauge lat: %.4f   dynamic rows: %d   period: %s .. %s", rep.info["gauge_lat"], len(dyn),
             rep.info["date_min"], rep.info["date_max"])
    if cfg.exclude_years:
        log.info("after dropping %s: %d rows", list(cfg.exclude_years), len(df))
    df = U.assign_split(df, cfg.split)
    keep = ["basin_id", "date", "split"] + fs["features"] + fs["static"] + [fs["target"]]
    df = df[keep]
    sess.frames = {nm: df[df["split"] == nm].copy() for nm in C.SPLITS}
    f = sess.frames
    log.info("rows  train=%d  val=%d  test=%d", len(f["train"]), len(f["val"]), len(f["test"]))
    for nm in C.SPLITS:
        log.info("%-5s years: %s", nm, sorted(int(y) for y in f[nm]["date"].dt.year.unique()))
    sess.basin_std, _ = compute_basin_std(f["train"], fs["target"], eps=cfg.nse_eps, y_tr=fs["y_transform"])
    log.info("basin_std[%s] = %s", sess.basin_id, sess.basin_std.get(sess.basin_id))
    return rep


def prepare_finetune(sess: FinetuneSession):
    """Datasets with the PRETRAIN scalers, model with pretrained weights (strict=True), optional freezing."""
    cfg, fs, pc = sess.cfg, sess.fs_cfg, sess.pre_cfg
    sX, sS, sY = sess.scalers
    for nm in C.SPLITS:
        sess.datasets[nm] = StreamflowDataset(sess.frames[nm], fs["features"], fs["target"], fs["static"],
                                              fs["seq_len"], fs["horizon"], sX, sS, sY, fs["y_transform"])
    set_all_seeds(cfg.seed)
    model = LSTMStreamflow(int(fs["input_size"]), int(pc["hidden"]), int(pc["num_layers"]), int(fs["horizon"]),
                           float(pc["dropout"])).to(sess.device)
    state = torch.load(sess.pre_run_dir / "model_state.pt", map_location=sess.device)
    missing, unexpected = model.load_state_dict(state, strict=True)
    log.info("loaded pretrained weights (missing=%d, unexpected=%d)", len(missing), len(unexpected))
    if cfg.freeze_shared:
        for p in model.lstm_shared.parameters():
            p.requires_grad = False
        trainable = [p for p in model.parameters() if p.requires_grad]
        log.info("lstm_shared frozen -> trainable params: %d", sum(p.numel() for p in trainable))
    else:
        trainable = list(model.parameters())
        log.info("all layers trainable -> params: %d", sum(p.numel() for p in trainable))
    sess.model = model
    sess.optimizer = torch.optim.Adam(trainable, lr=cfg.lr)
    tr = sess.datasets["train"]
    log.info("  train windows %d | val windows %d | test windows %d | %d updates/epoch", len(tr),
             len(sess.datasets["val"]), len(sess.datasets["test"]), max(1, len(tr) // cfg.batch))


def _predict_frame(sess: FinetuneSession, model, ds) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fs = sess.fs_cfg
    pred, obs, _, didx = predict(model, ds, sess.device, batch=1024, sY=sess.scalers[2],
                                 y_transform=fs["y_transform"], amp=sess.cfg.amp, desc="predict")
    return pred, obs, didx


def zero_shot(sess: FinetuneSession) -> dict:
    """The pretrained model on UBA-test BEFORE fine-tuning (reference metrics per lead)."""
    from .metrics import metrics_per_lead
    pred, obs, didx = _predict_frame(sess, sess.model, sess.datasets["test"])
    sess.zero_shot = {"metrics": metrics_per_lead(obs, pred, "stream_"), "pred": pred, "obs": obs, "didx": didx}
    m = sess.zero_shot["metrics"]
    log.info("zero-shot (pretrained, no FT) UBA test: NSE lead1 %.3f | NSE mean over leads %.3f",
             m["stream_nse_lead1"], m["stream_nse_mean_over_leads"])
    return m


def train_finetune(sess: FinetuneSession, reporter=None, resume: bool = False) -> dict:
    cfg, fs, pc, rd = sess.cfg, sess.fs_cfg, sess.pre_cfg, sess.run_dir
    loss = NSEStarLoss(sess.datasets["train"].basin_ids, sess.basin_std, cfg.nse_eps)
    write_status(rd, "running", stage="train")
    hist = fit(sess.model, sess.optimizer, sess.datasets["train"], sess.datasets["val"], loss,
               epochs=cfg.epochs, patience=cfg.patience, batch=cfg.batch, seed=cfg.seed, device=sess.device,
               run_dir=rd, resume=resume, max_steps_per_epoch=cfg.max_steps_per_epoch,
               max_val_steps=cfg.max_val_steps, amp=cfg.amp, num_workers=int(cfg.num_workers or 0),
               reporter=reporter, y_inverse=make_inverse(sess.scalers[2], fs["y_transform"]),
               extra_ckpt={"run_id": sess.run_id}, log_every=10)
    sess.hist = hist
    # ---- reference artifacts (Cell 11)
    ft_cfg = dict(seq_len=fs["seq_len"], horizon=fs["horizon"], batch=cfg.batch, epochs=cfg.epochs,
                  patience=cfg.patience, nse_eps=cfg.nse_eps, y_transform=fs["y_transform"])
    torch.save(sess.model.state_dict(), rd / "model_state.pt")
    with open(rd / "scalers.pkl", "wb") as f:
        pickle.dump(sess.scalers, f)
    save_json({**ft_cfg, "hidden": pc["hidden"], "num_layers": pc["num_layers"], "dropout": pc["dropout"],
               "lr": cfg.lr, "freeze_shared": cfg.freeze_shared,
               "pretrained_run_dir": rel_to(sess.pre_run_dir, sess.settings.runs_root),
               "n_pretrain_basins": sess.n_pretrain_basins, "pretrain_seed": sess.pre_payload.get("seed"),
               "seed": cfg.seed, "smoke": cfg.smoke, "amp": cfg.amp}, rd / "config.json")
    save_json({"features": fs["features"], "static": fs["static"], "target": fs["target"],
               "seq_len": fs["seq_len"], "horizon": fs["horizon"], "y_transform": fs["y_transform"],
               "input_size": fs["input_size"]}, rd / "feature_static_config.json")
    save_json({"eps": cfg.nse_eps, "basin_std": sess.basin_std}, rd / "basin_std.json")
    save_json({"basin_id": sess.basin_id, "input_dir": str(sess.settings.uba_dir),
               "dynamic_csv": sess.files.get("dynamic_csv"), "attributes_csv": sess.files.get("attributes_csv"),
               "gauge_lat": sess.report.info.get("gauge_lat") if sess.report else None,
               "split": {k: list(v) for k, v in cfg.split.items()}, "exclude_years": cfg.exclude_years},
              rd / "basin_payload.json")
    save_json({"history": hist, "n_basins": 1}, rd / "ft_history.json")
    write_status(rd, "trained", stage="train", best_epoch=hist["best_epoch"], best_val=hist["best_val"])
    log.info("saved fine-tuned model + scalers + configs -> %s", rd)
    return hist


def evaluate_finetune(sess: FinetuneSession) -> pd.DataFrame:
    """UBA test: NSE/KGE/logNSE/FHV/FLV per lead for the fine-tuned model and zero-shot."""
    from .metrics import metrics_per_lead, metrics_table
    fs, rd = sess.fs_cfg, sess.run_dir
    pred, obs, didx = _predict_frame(sess, sess.model, sess.datasets["test"])
    ft = metrics_per_lead(obs, pred, "stream_")
    ft["n_windows"] = int(len(didx))
    if sess.zero_shot is None:
        zero_shot(sess)
    zs = dict(sess.zero_shot["metrics"]); zs["n_windows"] = int(len(sess.zero_shot["didx"]))
    H = int(fs["horizon"])
    issue = sess.datasets["test"].decode_dates(didx)
    rows = []
    for h in range(H):
        rows.append(pd.DataFrame({"issue_date": issue, "lead": h + 1,
                                  "target_date": issue + pd.Timedelta(days=h),
                                  "obs": obs[:, h], "pred": pred[:, h], "pred_zero_shot": sess.zero_shot["pred"][:, h]}))
    sess.predictions = pd.concat(rows, ignore_index=True)
    sess.predictions.to_csv(rd / "predictions_test.csv", index=False)
    sess.results = {"finetuned": ft, "zero_shot": zs}
    save_json({"basin_id": sess.basin_id, "test": sess.results, "history": sess.hist,
               "pretrained_run_dir": rel_to(sess.pre_run_dir, sess.settings.runs_root),
               "n_pretrain_basins": sess.n_pretrain_basins, "pretrain_seed": sess.pre_payload.get("seed"),
               "seed": sess.cfg.seed, "freeze_shared": sess.cfg.freeze_shared, "smoke": sess.cfg.smoke,
               "uba_dir": str(sess.settings.uba_dir), "run_dir": sess.run_rel, "run_id": sess.run_id},
              rd / "results_uba_test.json")
    save_json({**process_peak(), **gpu_memory()}, rd / "resources.json")
    write_status(rd, "finished", stage="evaluate")
    t = pd.concat({"fine-tuned": metrics_table(ft, H), "zero-shot": metrics_table(zs, H)}, axis=1)
    log.info("UBA test NSE lead1: fine-tuned %.3f | zero-shot %.3f", ft["stream_nse_lead1"], zs["stream_nse_lead1"])
    return t


def find_finetune_for(settings: Settings, pretrain_run, smoke: bool, seed: int = 42,
                      freeze_shared: bool = False) -> Path | None:
    """Newest finished fine-tuning run made from ``pretrain_run`` with this seed / freeze setting."""
    base = settings.runs_root / ("smoke" if smoke else "") / "finetune"
    pre_rel = rel_to(pretrain_run, settings.runs_root)
    for r in sorted(list_runs(base, "*/*/n*/seed*/seq*", statuses=("finished",)), key=lambda p: p.name, reverse=True):
        c = load_json(r / "config.json") if (r / "config.json").exists() else {}
        if (c.get("pretrained_run_dir") == pre_rel and c.get("seed") == seed
                and bool(c.get("freeze_shared")) == bool(freeze_shared)):
            return r
    return None


def run_finetune(cfg: C.FinetuneConfig, settings: Settings | None = None, pretrained_run="latest",
                 n_basins=None, pretrain_seed=None, reporter_factory=make_reporter) -> FinetuneSession:
    sess = start_finetune(cfg, settings, pretrained_run, n_basins, pretrain_seed)
    load_uba(sess)
    sess.report.print_summary()
    prepare_finetune(sess)
    zero_shot(sess)
    reporter = reporter_factory(sess) if reporter_factory else None
    if reporter is not None:
        with reporter:
            train_finetune(sess, reporter)
    else:
        train_finetune(sess)
    evaluate_finetune(sess)
    return sess
