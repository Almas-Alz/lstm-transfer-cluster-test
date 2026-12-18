"""Collect finished pretrain / fine-tuning runs into tables: metrics as a function of N (and seed)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import constants as C
from .runs import list_runs, load_json, rel_to

METRICS = ["nse", "kge", "lognse", "fhv", "flv"]


def _base(runs_root, smoke) -> Path:
    return Path(runs_root) / ("smoke" if smoke else "")


def collect_pretrain(runs_root, smoke: bool, latest_only: bool = True) -> pd.DataFrame:
    """One row per finished pretrain run (summary.json). ``latest_only``: newest run per (N, seed)."""
    rows = []
    for r in list_runs(_base(runs_root, smoke) / "pretrain", "*/*/n*/seed*/seq*", statuses=("finished",),
                       require=("summary.json",)):
        s = load_json(r / "summary.json")
        row = {"pretrain_run": rel_to(r, runs_root), "n_basins": s["n_basins"], "seed": s["seed"],
               "sample_seed": s.get("sample_seed"), "best_epoch": s.get("best_epoch"), "best_val": s.get("best_val"),
               "epochs_run": s.get("epochs_run"), "n_ok": s.get("n_ok"), "time": r.name.split("_", 2)[-1]}
        for m in METRICS:
            for agg in ("mean", "median"):
                vals = s.get(f"{m}_{agg}_per_lead") or []
                for h, v in enumerate(vals, 1):
                    row[f"pre_{m}_{agg}_lead{h}"] = v
        for reg, v in (s.get("nse_median_by_region_lead1") or {}).items():
            row[f"pre_nse_median_lead1_{reg}"] = v
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values(["n_basins", "seed", "time"])
    if latest_only:
        df = df.groupby(["n_basins", "seed"], as_index=False).tail(1)
    return df.reset_index(drop=True)


def collect_finetune(runs_root, smoke: bool, latest_only: bool = True) -> pd.DataFrame:
    """One row per finished fine-tuning run (results_uba_test.json)."""
    rows = []
    for r in list_runs(_base(runs_root, smoke) / "finetune", "*/*/n*/seed*/seq*", statuses=("finished",),
                       require=("results_uba_test.json",)):
        s = load_json(r / "results_uba_test.json")
        row = {"ft_run": rel_to(r, runs_root), "pretrain_run": s.get("pretrained_run_dir"),
               "n_basins": s.get("n_pretrain_basins"), "pretrain_seed": s.get("pretrain_seed"),
               "ft_seed": s.get("seed"), "freeze_shared": s.get("freeze_shared"),
               "ft_best_epoch": (s.get("history") or {}).get("best_epoch"), "time": r.name.split("_", 2)[-1]}
        for tag, key in (("ft", "finetuned"), ("zs", "zero_shot")):
            met = (s.get("test") or {}).get(key, {})
            for m in METRICS:
                for h in range(1, C.HORIZON + 1):
                    row[f"{tag}_{m}_lead{h}"] = met.get(f"stream_{m}_lead{h}", np.nan)
            row[f"{tag}_nse_mean_over_leads"] = met.get("stream_nse_mean_over_leads", np.nan)
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values(["n_basins", "pretrain_seed", "ft_seed", "time"])
    if latest_only:
        df = df.groupby(["pretrain_run", "ft_seed", "freeze_shared"], as_index=False, dropna=False).tail(1)
    return df.reset_index(drop=True)


def comparison_table(pre: pd.DataFrame, ft: pd.DataFrame) -> pd.DataFrame:
    """Pretrain runs joined with their fine-tuning runs (one row per FT run; pretrain-only rows kept)."""
    if pre.empty:
        return pre
    if ft.empty:
        return pre.copy()
    ftc = ft.drop(columns=["n_basins"]).rename(columns={"time": "ft_time"})
    return pre.merge(ftc, on="pretrain_run", how="left").sort_values(["n_basins", "seed"]).reset_index(drop=True)


def by_n(table: pd.DataFrame, cols) -> pd.DataFrame:
    """Mean / std / count over seeds for each N."""
    cols = [c for c in cols if c in table.columns]
    g = table.groupby("n_basins")[cols].agg(["mean", "std", "count"])
    return g


def headline(table: pd.DataFrame) -> pd.DataFrame:
    """Compact table: N, seed, pretrain-test median NSE (lead 1/7), UBA-test NSE (FT, zero-shot)."""
    cols = {"n_basins": "N", "seed": "seed", "pre_nse_median_lead1": "pretrain NSE med L1",
            "pre_nse_median_lead7": "pretrain NSE med L7", "ft_nse_lead1": "UBA FT NSE L1",
            "ft_nse_lead7": "UBA FT NSE L7", "zs_nse_lead1": "UBA zero-shot NSE L1",
            "ft_kge_lead1": "UBA FT KGE L1", "best_epoch": "pre best ep", "ft_best_epoch": "FT best ep"}
    have = [c for c in cols if c in table.columns]
    return table[have].rename(columns=cols)


def pretrain_tables(per: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(mean/median NSE per lead, mean NSE lead 1 by region) - the reference printout as tables."""
    ok = per[per["status"] == "ok"]
    leads = pd.DataFrame({
        "NSE mean": [ok[f"stream_nse_lead{h}"].mean() for h in range(1, horizon + 1)],
        "NSE median": [ok[f"stream_nse_lead{h}"].median() for h in range(1, horizon + 1)],
        "KGE median": [ok[f"stream_kge_lead{h}"].median() for h in range(1, horizon + 1)],
    }, index=pd.Index(range(1, horizon + 1), name="lead")).round(3)
    reg = ok.groupby("region")["stream_nse_lead1"].agg(["count", "mean", "median"]).round(3)
    reg.index = [C.REGION_DISPLAY.get(r, r) for r in reg.index]
    return leads, reg


def load_history(run_dir) -> dict:
    """Learning-curve dict (as returned by training.fit) from a run dir's history.json - no torch needed.
    best_epoch = epoch with the lowest val loss (early stopping restores exactly that one)."""
    fp = Path(run_dir) / "history.json"
    rows = load_json(fp) if fp.exists() else []
    val = [r["val_loss"] for r in rows]
    best = int(np.nanargmin(val)) + 1 if val else -1
    return {"train": [r["train_loss"] for r in rows], "val": val,
            "val_nse_median": [r.get("val_nse_median") for r in rows],
            "best_epoch": best, "best_val": val[best - 1] if val else float("nan"), "epochs_run": len(rows)}
