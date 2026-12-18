"""Scalers, y-transform and per-basin std (reference Cell 7).

``fit_scalers`` is the reference function (row-level, needs statics as columns of ``train_df``).
``fit_scalers_large`` gives the same fitted scalers for many basins with bounded memory:
X/y StandardScaler via ``partial_fit`` over row chunks, statics via ``sample_weight`` = number of
train rows of each basin (= fitting on the repeated per-row statics, as the reference does).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler


def make_scaler(kind):
    kind = (kind or "none").lower()
    return {"none": None, "standard": StandardScaler(),
            "robust": RobustScaler(quantile_range=(10, 90)), "minmax": MinMaxScaler()}[kind]


def apply_y_transform(a, mode):
    a = np.asarray(a, np.float64)
    return a if (mode or "none") == "none" else np.log1p(np.maximum(a, 0.0))


def invert_y_transform(a, mode):
    a = np.asarray(a, np.float64)
    return a if (mode or "none") == "none" else np.expm1(a)


def transform_1col(s, a):
    return a if s is None else s.transform(a)


def inverse_1col(s, a):
    return a if s is None else s.inverse_transform(a)


def fit_scalers(train_df, feats, stats, target, x_kind, s_kind, y_kind, y_tr):
    """Reference implementation (statics must be columns of ``train_df``)."""
    d = train_df.dropna(subset=feats + [target]).copy()
    if len(d) == 0:
        raise ValueError("no data for scalers")
    sX = make_scaler(x_kind); sX and sX.fit(d[feats].to_numpy())
    sS = None
    if stats:
        ds = train_df.dropna(subset=stats).copy(); sS = make_scaler(s_kind); sS and sS.fit(ds[stats].to_numpy())
    sY = make_scaler(y_kind); sY and sY.fit(apply_y_transform(d[[target]].to_numpy(), y_tr))
    return sX, sS, sY


def fit_scalers_large(train_df, static_df, feats, stats, target, x_kind, s_kind, y_kind, y_tr,
                      chunk_rows: int = 2_000_000):
    """Same scalers as ``fit_scalers`` on ``train_df`` merged with ``static_df`` (index basin_id),
    without materialising the merge. Non-standard kinds fall back to an exact full fit."""
    mask = train_df[feats + [target]].notna().all(axis=1).to_numpy()
    if not mask.any():
        raise ValueError("no data for scalers")

    def _fit_rows(kind, get_block):
        sc = make_scaler(kind)
        if sc is None:
            return None
        if isinstance(sc, StandardScaler):
            for a in range(0, len(train_df), chunk_rows):
                m = mask[a:a + chunk_rows]
                if m.any():
                    sc.partial_fit(get_block(slice(a, a + chunk_rows))[m])
        else:
            sc.fit(get_block(slice(None))[mask])
        return sc

    sX = _fit_rows(x_kind, lambda sl: train_df[feats].iloc[sl].to_numpy(np.float64))
    sY = _fit_rows(y_kind, lambda sl: apply_y_transform(train_df[[target]].iloc[sl].to_numpy(np.float64), y_tr))

    sS = None
    if stats:
        sS = make_scaler(s_kind)
        if sS is not None:
            counts = train_df.groupby("basin_id", observed=True).size()
            counts = counts[counts > 0]
            S = static_df.loc[counts.index.astype(str), stats]
            ok = S.notna().all(axis=1).to_numpy()
            S, w = S.to_numpy(np.float64)[ok], counts.to_numpy(np.float64)[ok]
            if isinstance(sS, StandardScaler):
                sS.fit(S, sample_weight=w)
            else:
                sS.fit(np.repeat(S, w.astype(np.int64), axis=0))
    return sX, sS, sY


def compute_basin_std(train_df, target, eps=0.1, y_tr="none"):
    d = train_df[["basin_id", target]].dropna().copy()
    d["basin_id"] = d["basin_id"].astype(str)
    d["_y"] = apply_y_transform(d[target].to_numpy(np.float64), y_tr)
    std = d.groupby("basin_id")["_y"].std(ddof=0).to_dict()
    for k, v in list(std.items()):
        if not np.isfinite(v) or v < 1e-12:
            std[k] = 0.0
    return std, float(eps)


def describe_scalers(scalers, feats, stats, target) -> pd.DataFrame:
    """Means / scales of the fitted scalers, for display."""
    sX, sS, sY = scalers
    rows = []
    for sc, cols, kind in [(sX, feats, "dynamic"), (sS, stats, "static"), (sY, [target], "target")]:
        if sc is None:
            continue
        mean = getattr(sc, "mean_", getattr(sc, "center_", None))
        scale = getattr(sc, "scale_", None)
        for i, c in enumerate(cols):
            rows.append({"group": kind, "column": c,
                         "center": None if mean is None else float(mean[i]),
                         "scale": None if scale is None else float(scale[i])})
    return pd.DataFrame(rows)
