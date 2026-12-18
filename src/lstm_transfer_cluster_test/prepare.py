"""One-off preparation of the pretraining data (raw Caravan CSV -> Parquet + JSON).

* Candidates and the coverage filter follow the reference notebook (``candidate_basins``,
  ``basin_passes_coverage``) rule by rule; the filter additionally records WHY a basin failed.
* Every basin that passes is written to ``dynamic.parquet`` / ``static.parquet`` (not only a sample).
  Only the rows inside the region's train..test period are kept (the reference drops the others too).
* Samples follow the reference rule: shuffle the sorted candidate pool with ``random.Random(seed)``
  and take the first N basins that pass. Hence samples of the same seed are nested
  (basins_100 ⊂ basins_300 ⊂ ...) and any N can be built later from ``coverage_filter.csv`` alone.
"""
from __future__ import annotations

import hashlib
import json
import logging
import multiprocessing as mp
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm.auto import tqdm

from . import constants as C
from .resources import PeakMemory, available_cpus, fmt_bytes

log = logging.getLogger(__name__)

DYNAMIC_FILE, STATIC_FILE = "dynamic.parquet", "static.parquet"
FILTER_FILE, META_FILE = "coverage_filter.csv", "prepare_meta.json"
SAMPLES_DIR = "samples"


# --------------------------------------------------------------------------- configuration
def prepare_config(filter_seq_len=C.FILTER_SEQ_LEN, filter_horizon=C.FILTER_HORIZON) -> dict:
    """Everything the filter / Parquet content depends on (hashed into prepare_meta.json).
    The window length of the filter is FILTER_SEQ_LEN+FILTER_HORIZON (= Colab basin list), not SEQ_LEN."""
    return {
        "regions": list(C.PRETRAIN_REGIONS),
        "features": list(C.FEATURES),
        "target": C.TARGET,
        "static": list(C.STATIC),
        "region_splits": C.json_splits({r: C.REGION_SPLITS[r] for r in C.PRETRAIN_REGIONS}),
        "seq_len": int(filter_seq_len),
        "horizon": int(filter_horizon),
        "cov": [C.COV_TRAIN, C.COV_VAL, C.COV_TEST],
        "min_win": [C.MIN_WIN_TRAIN, C.MIN_WIN_VAL, C.MIN_WIN_TEST],
        "snow_threshold": C.SNOW_THRESHOLD,
        "storage": "rows within [train_start, test_end] per region; dynamics float32; statics float64",
    }


def config_hash(cfg: dict) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def default_prepared_dir(prepared_root, filter_seq_len=C.FILTER_SEQ_LEN, filter_horizon=C.FILTER_HORIZON) -> Path:
    return Path(prepared_root) / f"caravan5_filterseq{filter_seq_len}_h{filter_horizon}"


# --------------------------------------------------------------------------- attributes (reference Cell 4)
def load_caravan_attributes(caravan_dir, regions, which) -> pd.DataFrame:
    dfs = []
    for r in regions:
        fp = os.path.join(caravan_dir, "attributes", r, f"{which}_{r}.csv")
        if not os.path.exists(fp):
            log.warning("missing attributes file: %s", fp)
            continue
        a = pd.read_csv(fp)
        if "basin_id" not in a.columns:
            for c in ["gauge_id", "station_id", "id", "basin", "gauge"]:
                if c in a.columns:
                    a = a.rename(columns={c: "basin_id"})
                    break
        a["basin_id"] = a["basin_id"].astype(str)
        if a["basin_id"].str.startswith(r + "_").mean() < 0.5:
            a["basin_id"] = r + "_" + a["basin_id"]
        dfs.append(a)
    if not dfs:
        raise RuntimeError(f"No attributes loaded from {caravan_dir}")
    return pd.concat(dfs, ignore_index=True)


def load_attributes(caravan_dir, regions=C.PRETRAIN_REGIONS) -> pd.DataFrame:
    """``attrs_idx`` of the reference: other + caravan attributes side by side, index basin_id."""
    other = load_caravan_attributes(caravan_dir, regions, "attributes_other").set_index("basin_id")
    car = load_caravan_attributes(caravan_dir, regions, "attributes_caravan").set_index("basin_id")
    attrs = pd.concat([other, car], axis=1)
    missing = [c for c in C.STATIC if c not in attrs.columns]
    if missing:
        raise KeyError(f"Missing statics in attributes: {missing}")
    return attrs


def candidate_basins(attrs_idx: pd.DataFrame, regions, static_cols, snow_thr=None) -> list[str]:
    reg = attrs_idx.index.to_series().str.split("_").str[0]
    sub = attrs_idx[reg.isin(regions)]
    sub = sub[sub[static_cols].notna().all(axis=1)]
    if snow_thr is not None:
        sub = sub[sub["frac_snow"].notna() & (sub["frac_snow"] > snow_thr)]
    return sorted(sub.index.tolist())


# --------------------------------------------------------------------------- coverage filter (reference Cell 5)
def _count_valid_windows(v, L) -> int:
    v = np.asarray(v, bool)
    if v.size < L or not v.any():
        return 0
    edges = np.diff(np.concatenate(([0], v.view(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return int(np.maximum((ends - starts) - L + 1, 0).sum())


def coverage_check(d: pd.DataFrame, region_splits_r: dict, feature_cols, target_col, seq_len, horizon,
                   cov, min_win) -> tuple[bool, str, dict, pd.DataFrame]:
    """Rules of ``basin_passes_coverage`` (reference), but returning the reason and stats.
    ``d`` has a datetime column ``date``. Returns (passed, reason, stats, rows_in_splits)."""
    s = region_splits_r
    d = d.copy()
    d["split"] = None
    for nm in C.SPLITS:
        d.loc[(d["date"] >= s[nm][0]) & (d["date"] <= s[nm][1]), "split"] = nm
    d = d[d["split"].notna()].sort_values("date").reset_index(drop=True)
    minlen = seq_len + horizon
    stats: dict = {"n_rows": int(len(d))}
    passed, reason = True, "ok"
    for nm, cthr, mwin in zip(C.SPLITS, cov, min_win):
        ds = d[d["split"] == nm]
        stats[f"rows_{nm}"] = int(len(ds))
        if len(ds) == 0:
            passed, reason = False, f"{nm}: empty"
            break
        good = float(ds[[target_col]].notna().all(axis=1).mean())
        stats[f"cov_{nm}"] = round(good, 4)
        if good < cthr:
            passed, reason = False, f"{nm}: cov {good:.2f}<{cthr}"
            break
        if len(ds) < minlen:
            passed, reason = False, f"{nm}: <{minlen} days"
            break
        Xok = np.isfinite(ds[feature_cols].to_numpy(np.float64)).all(1)
        yok = np.isfinite(ds[target_col].to_numpy(np.float64))
        cnt = _count_valid_windows(Xok & yok, minlen)
        stats[f"win_{nm}"] = cnt
        if cnt < mwin:
            passed, reason = False, f"{nm}: win {cnt}<{mwin}"
            break
    return passed, reason, stats, d.drop(columns="split")


def _check_basin(task: dict) -> dict:
    """Worker: read only the needed columns of one basin CSV and apply the coverage filter."""
    b, cfg, caravan_dir = task["basin"], task["cfg"], task["caravan_dir"]
    out = {"basin_id": b, "region": b.split("_")[0], "passed": False, "reason": "", "data": None}
    region = out["region"]
    if region not in cfg["region_splits"]:
        out["reason"] = "no splits"
        return out
    fp = os.path.join(caravan_dir, "timeseries", "csv", region, f"{b}.csv")
    if not os.path.exists(fp):
        out["reason"] = "missing csv"
        return out
    cols = ["date"] + cfg["features"] + [cfg["target"]]
    try:
        d = pd.read_csv(fp, usecols=cols, parse_dates=["date"])
        passed, reason, stats, rows = coverage_check(
            d, cfg["region_splits"][region], cfg["features"], cfg["target"],
            cfg["seq_len"], cfg["horizon"], cfg["cov"], cfg["min_win"])
    except Exception as e:  # the reference treats any error as "not eligible"
        out["reason"] = f"error: {type(e).__name__}: {e}"[:200]
        return out
    out.update(stats)
    out["passed"], out["reason"] = passed, reason
    if passed:
        out["data"] = {
            "date": rows["date"].to_numpy("datetime64[D]"),
            **{c: rows[c].to_numpy(np.float32) for c in cfg["features"] + [cfg["target"]]},
        }
    return out


def _dynamic_schema(cfg) -> pa.Schema:
    return pa.schema([("date", pa.date32()), ("basin_id", pa.string())]
                     + [(c, pa.float32()) for c in cfg["features"] + [cfg["target"]]])


def _to_table(results: list[dict], cfg) -> pa.Table:
    cols = cfg["features"] + [cfg["target"]]
    n = [len(r["data"]["date"]) for r in results]
    arrays = {
        "date": pa.array(np.concatenate([r["data"]["date"] for r in results]), pa.date32()),
        "basin_id": pa.array(np.repeat([r["basin_id"] for r in results], n), pa.string()),
    }
    for c in cols:
        arrays[c] = pa.array(np.concatenate([r["data"][c] for r in results]), pa.float32())
    return pa.Table.from_pydict(arrays, schema=_dynamic_schema(cfg))


# --------------------------------------------------------------------------- main entry point
def run_prepare(caravan_dir, out_dir, workers: int | None = None, force: bool = False,
                sample_sizes=C.SAMPLE_SIZES, sample_seed=C.SAMPLE_SEED,
                basins_per_row_group: int = 50, limit: int | None = None) -> dict:
    """Build ``out_dir`` with dynamic/static Parquet, the coverage-filter cache, meta and samples.
    Skips the work if ``out_dir`` is complete and was built with the same config (unless ``force``).
    ``limit`` (tests only) restricts the number of candidates."""
    caravan_dir, out_dir = Path(caravan_dir), Path(out_dir)
    cfg = prepare_config()
    h = config_hash(cfg)
    meta_fp = out_dir / META_FILE
    if not force and meta_fp.exists():
        meta = json.loads(meta_fp.read_text())
        complete = all((out_dir / f).exists() for f in (DYNAMIC_FILE, STATIC_FILE, FILTER_FILE))
        if meta.get("config_hash") == h and complete:
            log.info("prepared data is up to date (%s, hash %s) - skipping", out_dir, h)
            for n in sample_sizes:
                load_sample(out_dir, n, sample_seed)
            meta["skipped"] = True
            return meta
        if meta.get("config_hash") != h:
            raise RuntimeError(f"{out_dir} was prepared with another config (hash {meta.get('config_hash')} != {h}). "
                               "Use force=True or another output directory.")
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = workers or max(1, min(available_cpus() - 1, 10))

    with PeakMemory() as pm:
        attrs = load_attributes(caravan_dir, cfg["regions"])
        cands = candidate_basins(attrs, cfg["regions"], cfg["static"], cfg["snow_threshold"])
        if limit:
            cands = cands[:limit]
        log.info("candidates: %d, workers: %d", len(cands), workers)

        tasks = [{"basin": b, "cfg": cfg, "caravan_dir": str(caravan_dir)} for b in cands]
        rows, buf = [], []
        tmp_fp = out_dir / (DYNAMIC_FILE + ".tmp")
        writer = pq.ParquetWriter(tmp_fp, _dynamic_schema(cfg), compression="zstd")
        n_dyn_rows = 0
        ctx = mp.get_context("spawn")  # safe inside Jupyter kernels (no fork of a threaded process)
        try:
            with ctx.Pool(workers) as pool:
                for res in tqdm(pool.imap(_check_basin, tasks, chunksize=4), total=len(tasks), desc="coverage filter"):
                    data = res.pop("data")
                    rows.append(res)
                    if res["passed"]:
                        res_d = dict(res, data=data)
                        buf.append(res_d)
                        if len(buf) >= basins_per_row_group:
                            t = _to_table(buf, cfg)
                            writer.write_table(t, row_group_size=t.num_rows)
                            n_dyn_rows += t.num_rows
                            buf = []
            if buf:
                t = _to_table(buf, cfg)
                writer.write_table(t, row_group_size=t.num_rows)
                n_dyn_rows += t.num_rows
        finally:
            writer.close()
        os.replace(tmp_fp, out_dir / DYNAMIC_FILE)

        filt = pd.DataFrame(rows)
        filt.insert(2, "candidate_rank", np.arange(len(filt)))
        filt.to_csv(out_dir / FILTER_FILE, index=False)
        passed = filt.loc[filt["passed"], "basin_id"].tolist()

        static = attrs.loc[passed, cfg["static"]].astype(np.float64).reset_index().rename(columns={"index": "basin_id"})
        static.columns = ["basin_id"] + cfg["static"]
        pq.write_table(pa.Table.from_pandas(static, preserve_index=False), out_dir / STATIC_FILE, compression="zstd")

    per_region = {}
    for r in cfg["regions"]:
        fr = filt[filt["region"] == r]
        per_region[r] = {"candidates": int(len(fr)), "passed": int(fr["passed"].sum())}
    meta = {
        "config": cfg,
        "config_hash": h,
        "caravan_dir": str(caravan_dir),
        "created": datetime.now().isoformat(timespec="seconds"),
        "workers": workers,
        "seconds": round(pm.seconds, 1),
        "peak_rss_total_bytes": pm.peak_total,
        "peak_rss_main_bytes": pm.peak_main,
        "n_candidates": int(len(filt)),
        "n_passed": int(len(passed)),
        "n_dynamic_rows": int(n_dyn_rows),
        "per_region": per_region,
        "files": {f: (out_dir / f).stat().st_size for f in (DYNAMIC_FILE, STATIC_FILE, FILTER_FILE)},
        "rejection_reasons": filt.loc[~filt["passed"], "reason"].str.split(":").str[0].value_counts().to_dict(),
    }
    meta_fp.write_text(json.dumps(meta, indent=2))
    for n in sample_sizes:
        if n <= len(passed):
            save_sample(out_dir, n, sample_seed)
        else:
            log.warning("cannot build sample N=%d: only %d basins passed", n, len(passed))
    log.info("prepared %d/%d basins in %.0fs, peak RSS %s -> %s", len(passed), len(filt), pm.seconds,
             fmt_bytes(pm.peak_total), out_dir)
    return meta


# --------------------------------------------------------------------------- nested samples
def read_filter(prepared_dir) -> pd.DataFrame:
    f = pd.read_csv(Path(prepared_dir) / FILTER_FILE, dtype={"basin_id": str, "region": str, "reason": str})
    f["passed"] = f["passed"].astype(str).str.lower() == "true"
    return f


def sample_order(prepared_dir, seed: int = C.SAMPLE_SEED) -> list[str]:
    """Order in which the reference picks basins: shuffled sorted candidate pool, passing ones only."""
    filt = read_filter(prepared_dir)
    cands = sorted(filt["basin_id"].astype(str).tolist())
    passed = set(filt.loc[filt["passed"], "basin_id"])
    rng = random.Random(seed)
    rng.shuffle(cands)
    return [b for b in cands if b in passed]


def make_nested_sample(prepared_dir, n: int, seed: int = C.SAMPLE_SEED) -> list[str]:
    """Sample of any N (nested across N for a fixed seed) - reads no raw CSV, only the filter cache.
    Equivalent to the reference ``sample_eligible_global``."""
    order = sample_order(prepared_dir, seed)
    if n > len(order):
        raise ValueError(f"N={n} > {len(order)} basins that passed the coverage filter")
    basins = sorted(order[:n])
    static_ids = set(pq.read_table(Path(prepared_dir) / STATIC_FILE, columns=["basin_id"])["basin_id"].to_pylist())
    missing = [b for b in basins if b not in static_ids]
    if missing:
        raise RuntimeError(f"{len(missing)} sampled basins are missing in {STATIC_FILE}: {missing[:5]}")
    return basins


def sample_path(prepared_dir, n: int, seed: int) -> Path:
    return Path(prepared_dir) / SAMPLES_DIR / f"basins_n{n}_seed{seed}.json"


def save_sample(prepared_dir, n: int, seed: int = C.SAMPLE_SEED) -> Path:
    basins = make_nested_sample(prepared_dir, n, seed)
    fp = sample_path(prepared_dir, n, seed)
    fp.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_total": n, "seed": seed, "regions": list(C.PRETRAIN_REGIONS),
        "per_region": {r: sum(1 for b in basins if b.startswith(r + "_")) for r in C.PRETRAIN_REGIONS},
        "rule": "random.Random(seed).shuffle(sorted candidates); first n that pass the coverage filter",
        "basins": basins,
    }
    fp.write_text(json.dumps(payload, indent=2))
    return fp


def load_sample(prepared_dir, n: int, seed: int = C.SAMPLE_SEED) -> list[str]:
    """Basin list for N from ``samples/`` (built and saved on first use, e.g. N=1500)."""
    fp = sample_path(prepared_dir, n, seed)
    if not fp.exists():
        try:
            save_sample(prepared_dir, n, seed)
        except OSError:                       # read-only data dir (e.g. /shared/datasets): build, do not save
            return make_nested_sample(prepared_dir, n, seed)
    return json.loads(fp.read_text())["basins"]


def region_counts(basins) -> dict:
    return {r: sum(1 for b in basins if b.startswith(r + "_")) for r in C.PRETRAIN_REGIONS}


# --------------------------------------------------------------------------- summaries
def summary_table(prepared_dir, sizes=C.SAMPLE_SIZES, seed: int = C.SAMPLE_SEED) -> pd.DataFrame:
    """Per region: candidates, passed the filter, and how many basins each sample N takes."""
    filt = read_filter(prepared_dir)
    rows = []
    for r in C.PRETRAIN_REGIONS:
        fr = filt[filt["region"] == r]
        rows.append({"region": r, "name": C.REGION_DISPLAY[r], "candidates": len(fr), "passed": int(fr["passed"].sum())})
    df = pd.DataFrame(rows).set_index("region")
    for n in sizes:
        try:
            counts = region_counts(load_sample(prepared_dir, n, seed))
        except ValueError:
            continue
        df[f"N={n}"] = pd.Series(counts)
    df.loc["total"] = df.sum(numeric_only=True)
    df.loc["total", "name"] = "all"
    return df


def rejection_table(prepared_dir) -> pd.DataFrame:
    filt = read_filter(prepared_dir)
    bad = filt[~filt["passed"]].copy()
    bad["rule"] = bad["reason"].str.replace(r"[\d.]+", "#", regex=True)
    return bad.groupby(["region", "rule"]).size().unstack(fill_value=0)


def describe_meta(meta: dict) -> str:
    files = meta.get("files", {})
    lines = [
        f"  candidates / passed     {meta['n_candidates']} / {meta['n_passed']}",
        f"  dynamic rows            {meta.get('n_dynamic_rows', 0):,}",
        f"  time                    {meta['seconds']:.0f} s with {meta['workers']} worker processes",
        f"  peak RAM (all procs)    {fmt_bytes(meta['peak_rss_total_bytes'])} (main {fmt_bytes(meta['peak_rss_main_bytes'])})",
    ] + [f"  {f:23s} {fmt_bytes(sz)}" for f, sz in files.items()]
    return "\n".join(lines)
