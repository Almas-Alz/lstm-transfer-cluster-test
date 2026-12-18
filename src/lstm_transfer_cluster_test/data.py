"""Reading the prepared Parquet by basin list, per-region splits, data-range summaries."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as pads
import pyarrow.parquet as pq

from . import constants as C
from .prepare import DYNAMIC_FILE, STATIC_FILE

log = logging.getLogger(__name__)


def read_dynamic(prepared_dir, basins) -> pd.DataFrame:
    """Rows of ``basins`` from dynamic.parquet (predicate pushed down to the row groups).
    basin_id comes back as a categorical, date as datetime64."""
    basins = sorted(set(map(str, basins)))
    dset = pads.dataset(Path(prepared_dir) / DYNAMIC_FILE, format="parquet")
    tbl = dset.to_table(filter=pc.field("basin_id").isin(basins))
    df = tbl.to_pandas(date_as_object=False, strings_to_categorical=True)
    df["date"] = pd.to_datetime(df["date"])
    got = set(df["basin_id"].cat.categories) if len(df) else set()
    missing = [b for b in basins if b not in got]
    if missing:
        raise KeyError(f"{len(missing)} basins not found in {DYNAMIC_FILE}: {missing[:5]}")
    df["basin_id"] = df["basin_id"].cat.set_categories(basins)
    return df


def read_static(prepared_dir, basins, static_cols=C.STATIC) -> pd.DataFrame:
    basins = sorted(set(map(str, basins)))
    t = pq.read_table(Path(prepared_dir) / STATIC_FILE).to_pandas().set_index("basin_id")
    missing = [b for b in basins if b not in t.index]
    if missing:
        raise KeyError(f"{len(missing)} basins not found in {STATIC_FILE}: {missing[:5]}")
    return t.loc[basins, list(static_cols)]


def assign_split_per_region(df: pd.DataFrame, region_splits: dict) -> pd.Series:
    """Split label per row from the basin's region (reference ``assign_split_per_region``), as a
    categorical Series; rows outside every split get NaN."""
    bid = df["basin_id"]
    cats = bid.cat.categories if isinstance(bid.dtype, pd.CategoricalDtype) else None
    if cats is not None:
        cat_region = np.array([str(c).split("_")[0] for c in cats], dtype=object)
        region = cat_region[bid.cat.codes.to_numpy()]
    else:
        region = bid.astype(str).str.split("_").str[0].to_numpy()
    split = np.full(len(df), None, dtype=object)
    d = df["date"].to_numpy()
    for r, s in region_splits.items():
        m = region == r
        if not m.any():
            continue
        for nm in C.SPLITS:
            lo, hi = np.datetime64(s[nm][0]), np.datetime64(s[nm][1])
            split[m & (d >= lo) & (d <= hi)] = nm
    return pd.Series(pd.Categorical(split, categories=list(C.SPLITS)), index=df.index)


def split_frames(df: pd.DataFrame, region_splits: dict) -> dict[str, pd.DataFrame]:
    split = assign_split_per_region(df, region_splits)
    return {nm: df[(split == nm).to_numpy()].reset_index(drop=True) for nm in C.SPLITS}


def data_ranges(train_df: pd.DataFrame, static_df: pd.DataFrame | None, feats, target, stats) -> dict:
    """Quantiles of dynamics/target on pretraining train rows and of statics across basins.
    Saved as data_ranges.json in the pretrain run; fine-tuning compares UBA against it."""
    qs = [0, 1, 5, 50, 95, 99, 100]
    out = {"dynamic": {}, "static": {}}
    for c in list(feats) + [target]:
        v = train_df[c].to_numpy(np.float64)
        v = v[np.isfinite(v)]
        if len(v):
            p = np.percentile(v, qs)
            out["dynamic"][c] = {"min": p[0], "p1": p[1], "p5": p[2], "p50": p[3], "p95": p[4], "p99": p[5],
                                 "max": p[6], "mean": float(v.mean()), "std": float(v.std())}
    if static_df is not None:
        for c in stats:
            v = static_df[c].to_numpy(np.float64)
            v = v[np.isfinite(v)]
            if len(v):
                p = np.percentile(v, qs)
                out["static"][c] = {"min": p[0], "p5": p[2], "p50": p[3], "p95": p[4], "max": p[6], "mean": float(v.mean())}
    # floats for JSON
    return {g: {c: {k: float(x) for k, x in d.items()} for c, d in grp.items()} for g, grp in out.items()}


def split_summary(frames: dict) -> pd.DataFrame:
    rows = []
    for nm, f in frames.items():
        rows.append({"split": nm, "rows": len(f), "basins": f["basin_id"].nunique(),
                     "from": f["date"].min().date() if len(f) else None,
                     "to": f["date"].max().date() if len(f) else None})
    return pd.DataFrame(rows).set_index("split")
