"""Synthetic data for tests ONLY (never used by notebooks or scripts).

``make_caravan`` writes a tiny Caravan-like tree (attributes + timeseries CSVs) with the real column
names, so ``prepare.run_prepare`` runs on it unchanged. ``make_uba`` writes the two UBA CSVs in the
format of ``$DATA_ROOT/input_data_uba``. Values are random but physically plausible (mm/d).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from lstm_transfer_cluster_test import constants as C

STATIC_OTHER = ["gauge_lat", "gauge_lon", "area"]
STATIC_CARAVAN = [s for s in C.STATIC if s not in STATIC_OTHER]


def _dynamic(dates: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    n = len(dates)
    doy = dates.day_of_year.to_numpy()
    t = 10 + 12 * np.sin(2 * np.pi * (doy - 110) / 365.25) + rng.normal(0, 2, n)
    p = np.where(rng.random(n) < 0.35, rng.gamma(0.8, 6.0, n), 0.0)
    swe = np.maximum(0, 50 - 5 * t) * rng.uniform(0.5, 1.5)
    sm = np.clip(0.25 + 0.01 * pd.Series(p).rolling(10, min_periods=1).mean().to_numpy() + rng.normal(0, .02, n), 0.05, .5)
    q = np.maximum(0, 0.3 * pd.Series(p).ewm(alpha=0.1).mean().to_numpy() + 0.02 * np.maximum(t, 0) + rng.normal(0, .05, n))
    return pd.DataFrame({"date": dates, "temperature_2m_mean": t, "temperature_2m_max": t + 4,
                         "volumetric_soil_water_layer_1_mean": sm, "snow_depth_water_equivalent_mean": swe,
                         "total_precipitation_sum": p, "streamflow": q})


def _statics(rng, i) -> dict:
    return {"gauge_lat": rng.uniform(-40, 60), "gauge_lon": rng.uniform(-120, 150), "area": rng.uniform(50, 5000),
            "aridity_FAO_PM": rng.uniform(0.3, 3), "frac_snow": rng.uniform(0, 0.5),
            "moisture_index_FAO_PM": rng.uniform(-0.8, 0.8), "p_mean": rng.uniform(1, 6),
            "seasonality_FAO_PM": rng.uniform(0, 1.5)}


def make_caravan(root, n_per_region: int = 3, seed: int = 0) -> dict:
    """Per region: ``n_per_region`` good basins + special cases in camels:
    ``camels_bad_cov`` (val streamflow mostly NaN -> rejected), ``camels_nostatic`` (NaN static -> not a candidate),
    ``camels_gaps`` (good, but with NaNs and missing dates). Returns {"good": [...], "bad": [...], "nostatic": [...]}"""
    root = Path(root)
    rng = np.random.default_rng(seed)
    out = {"good": [], "bad": [], "nostatic": []}
    for r in C.PRETRAIN_REGIONS:
        s = C.REGION_SPLITS[r]
        dates = pd.date_range(pd.Timestamp(s["train"][0]) - pd.Timedelta(days=60),
                              pd.Timestamp(s["test"][1]) + pd.Timedelta(days=60), freq="D")
        names = [f"{r}_{i:03d}" for i in range(n_per_region)]
        if r == "camels":
            names += ["camels_bad_cov", "camels_nostatic", "camels_gaps"]
        attrs = []
        (root / "timeseries" / "csv" / r).mkdir(parents=True, exist_ok=True)
        (root / "attributes" / r).mkdir(parents=True, exist_ok=True)
        for i, b in enumerate(names):
            st = _statics(rng, i)
            if b == "camels_nostatic":
                st["area"] = np.nan
            attrs.append({"gauge_id": b, **st})
            d = _dynamic(dates, rng)
            if b == "camels_bad_cov":
                m = (d["date"] >= s["val"][0]) & (d["date"] <= s["val"][1])
                d.loc[m & (rng.random(len(d)) < 0.8), "streamflow"] = np.nan
                out["bad"].append(b)
            elif b == "camels_gaps":
                d.loc[rng.choice(len(d), 30, replace=False), "streamflow"] = np.nan
                d = d.drop(index=rng.choice(len(d), 200, replace=False))
                out["good"].append(b)
            elif b == "camels_nostatic":
                out["nostatic"].append(b)
            else:
                out["good"].append(b)
            d.to_csv(root / "timeseries" / "csv" / r / f"{b}.csv", index=False, date_format="%Y-%m-%d")
        a = pd.DataFrame(attrs)
        a[["gauge_id"] + STATIC_OTHER].to_csv(root / "attributes" / r / f"attributes_other_{r}.csv", index=False)
        a[["gauge_id"] + STATIC_CARAVAN].to_csv(root / "attributes" / r / f"attributes_caravan_{r}.csv", index=False)
    out["good"].sort()
    return out


def make_uba(uba_dir, seed: int = 1, start="1995-01-01", end="2025-12-31", n_attr_rows: int = 1,
             drop_columns=()) -> Path:
    """UBA CSVs in the format of input_data_uba (gauge_id 0, some missing dates in 2003/2022)."""
    uba_dir = Path(uba_dir)
    uba_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    d = _dynamic(pd.date_range(start, end, freq="D"), rng)
    gap = (d["date"] >= "2003-06-01") & (d["date"] < "2003-07-03")
    gap |= (d["date"] >= "2022-03-01") & (d["date"] < "2022-05-20")
    d = d[~gap].drop(columns=list(drop_columns))
    d.to_csv(uba_dir / "dynamic_forcings.csv", index=False, date_format="%Y-%m-%d")
    st = _statics(rng, 0)
    pd.DataFrame([{"gauge_id": k, **st} for k in range(n_attr_rows)]).to_csv(uba_dir / "attributes.csv", index=False)
    return uba_dir


def long_frame(n_basins: int = 3, days: int = 400, seed: int = 0, nan_frac: float = 0.002,
               drop_dates: int = 10, with_statics: bool = True) -> pd.DataFrame:
    """Long frame (basin_id, date, features, target[, statics]) with NaNs, missing dates and a duplicate."""
    rng = np.random.default_rng(seed)
    parts = []
    for i in range(n_basins):
        dates = pd.date_range("2000-01-01", periods=days + 20 * i, freq="D")
        d = _dynamic(dates, rng)
        d["basin_id"] = f"camels_{i:03d}" if i % 2 == 0 else f"camelsgb_{i:03d}"
        for c in C.FEATURES + [C.TARGET]:
            d.loc[rng.random(len(d)) < nan_frac, c] = np.nan
        d = d.drop(index=rng.choice(len(d), drop_dates, replace=False))
        if with_statics:
            for k, v in _statics(rng, i).items():
                d[k] = v
        parts.append(d)
    df = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=seed)      # unsorted on purpose
    df = pd.concat([df, df.iloc[[5]].assign(streamflow=123.0)], ignore_index=True)  # duplicate date: keep first
    return df
