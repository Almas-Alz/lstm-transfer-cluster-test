"""Metrics - verbatim from the reference (Cell 9)."""
from __future__ import annotations

import numpy as np

METRIC_NAMES = ["nse", "kge", "lognse", "fhv", "flv"]


def nse_metric(o, p):
    o = np.asarray(o).reshape(-1); p = np.asarray(p).reshape(-1)
    d = np.sum((o - o.mean()) ** 2)
    return np.nan if d == 0 else 1 - np.sum((o - p) ** 2) / d


def kge_metric(o, s):
    o = np.asarray(o, np.float64).reshape(-1); s = np.asarray(s, np.float64).reshape(-1)
    m = np.isfinite(o) & np.isfinite(s); o, s = o[m], s[m]
    if len(o) < 2 or np.std(o) == 0 or np.mean(o) == 0:
        return np.nan
    r = np.corrcoef(o, s)[0, 1] if np.std(s) > 0 else np.nan
    if not np.isfinite(r):
        return np.nan
    return float(1 - np.sqrt((r - 1) ** 2 + (np.std(s) / np.std(o) - 1) ** 2 + (np.mean(s) / np.mean(o) - 1) ** 2))


def lognse_metric(o, s, eps=1e-6):
    o = np.maximum(np.asarray(o, np.float64), 0); s = np.maximum(np.asarray(s, np.float64), 0)
    lo = np.log(o + eps); ls = np.log(s + eps); d = np.sum((lo - lo.mean()) ** 2)
    return np.nan if d == 0 else float(1 - np.sum((lo - ls) ** 2) / d)


def fhv_flv(o, s, fhv_top=0.02, flv_bottom=0.30, eps=1e-6):
    o = np.asarray(o, np.float64).reshape(-1); s = np.asarray(s, np.float64).reshape(-1)
    m = np.isfinite(o) & np.isfinite(s); o, s = o[m], s[m]
    if len(o) < 5:
        return (np.nan, np.nan)
    idx = np.argsort(o); nl = max(1, int(np.floor(flv_bottom * len(o)))); nh = max(1, int(np.floor(fhv_top * len(o))))
    lo = idx[:nl]; hi = idx[-nh:]; os_ = o[lo].sum(); ss_ = s[lo].sum(); oh_ = o[hi].sum(); sh_ = s[hi].sum()
    return (np.nan if abs(oh_) <= eps else 100 * (sh_ - oh_) / oh_, np.nan if abs(os_) <= eps else 100 * (ss_ - os_) / os_)


def metrics_per_lead(obs2d, sim2d, prefix="stream_"):
    N, H = obs2d.shape; out = {}
    for h in range(H):
        o = obs2d[:, h]; s = sim2d[:, h]; m = np.isfinite(o) & np.isfinite(s); o, s = o[m], s[m]
        if len(o) < 2:
            for k in METRIC_NAMES:
                out[f"{prefix}{k}_lead{h+1}"] = np.nan
            continue
        out[f"{prefix}nse_lead{h+1}"] = float(nse_metric(o, s))
        out[f"{prefix}kge_lead{h+1}"] = float(kge_metric(o, s))
        out[f"{prefix}lognse_lead{h+1}"] = float(lognse_metric(o, s))
        fhv, flv = fhv_flv(o, s); out[f"{prefix}fhv_lead{h+1}"] = float(fhv); out[f"{prefix}flv_lead{h+1}"] = float(flv)
    out[f"{prefix}nse_mean_over_leads"] = float(np.nanmean([out[f"{prefix}nse_lead{i+1}"] for i in range(H)]))
    return out


def metrics_table(metrics: dict, horizon: int, prefix="stream_"):
    """metrics_per_lead output -> DataFrame (rows = lead, columns = metric)."""
    import pandas as pd
    rows = [{"lead": h, **{k: metrics.get(f"{prefix}{k}_lead{h}", np.nan) for k in METRIC_NAMES}}
            for h in range(1, horizon + 1)]
    return pd.DataFrame(rows).set_index("lead")
