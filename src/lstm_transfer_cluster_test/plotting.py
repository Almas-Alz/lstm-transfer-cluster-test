"""Plots used by the notebooks (matplotlib only)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import constants as C


def pie_regions(counts: dict, title: str = "", ax=None):
    """Pie chart of basins per region, as in the reference notebook."""
    counts = {r: c for r, c in counts.items() if c > 0}
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    ax.pie(list(counts.values()), labels=[C.REGION_DISPLAY.get(r, r) for r in counts],
           autopct="%1.1f%%", startangle=90, counterclock=False)
    ax.set_title(title or f"{sum(counts.values())} basins")
    return ax


def pie_grid(samples: dict, ncols: int = 3):
    """One pie per sample N; ``samples`` = {title: region_counts}."""
    n = len(samples)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (title, counts) in zip(axes, samples.items()):
        pie_regions(counts, title, ax)
    for ax in axes[n:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def learning_curves(hist: dict, title: str = ""):
    """Train/val loss per epoch (+ val NSE if present); best epoch marked."""
    has_nse = bool(hist.get("val_nse_median"))
    fig, axes = plt.subplots(1, 2 if has_nse else 1, figsize=(12 if has_nse else 7, 4))
    axes = np.atleast_1d(axes)
    ep = np.arange(1, len(hist["train"]) + 1)
    axes[0].plot(ep, hist["train"], "o-", label="train")
    axes[0].plot(ep, hist["val"], "o-", label="val")
    if hist.get("best_epoch", -1) > 0:
        axes[0].axvline(hist["best_epoch"], color="grey", ls="--", lw=1, label=f"best ep {hist['best_epoch']}")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("NSE* loss"); axes[0].legend(); axes[0].grid(alpha=.3)
    if has_nse:
        axes[1].plot(ep, hist["val_nse_median"], "o-", color="C2")
        axes[1].set_xlabel("epoch"); axes[1].set_ylabel("val NSE (median over basins)"); axes[1].grid(alpha=.3)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def nse_boxplot_by_region(per_basin: pd.DataFrame, lead: int = 1):
    col = f"stream_nse_lead{lead}"
    regions = [r for r in C.PRETRAIN_REGIONS if r in set(per_basin["region"])]
    data = [per_basin.loc[per_basin["region"] == r, col].dropna().clip(lower=-1) for r in regions]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot(data, tick_labels=[C.REGION_DISPLAY[r] for r in regions], showfliers=False)
    ax.axhline(0, color="grey", lw=.8)
    ax.set_ylabel(f"NSE lead {lead} (clipped at -1)"); ax.grid(alpha=.3)
    ax.set_title("Pretraining basins, test years")
    fig.tight_layout()
    return fig


def obs_vs_pred(pred_df: pd.DataFrame, leads=(1, 7), title: str = "", max_days: int | None = None):
    """``pred_df`` columns: date (forecast issue: first target day), lead, obs, pred[, pred_zero_shot]."""
    fig, axes = plt.subplots(len(leads), 1, figsize=(14, 3.2 * len(leads)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, lead in zip(axes, leads):
        d = pred_df[pred_df["lead"] == lead].sort_values("target_date")
        if max_days:
            d = d.tail(max_days)
        ax.plot(d["target_date"], d["obs"], color="k", lw=1, label="observed")
        ax.plot(d["target_date"], d["pred"], color="C0", lw=1, label="fine-tuned")
        if "pred_zero_shot" in d:
            ax.plot(d["target_date"], d["pred_zero_shot"], color="C1", lw=.8, alpha=.7, label="zero-shot (pretrain)")
        ax.set_ylabel("streamflow, mm/d"); ax.set_title(f"lead {lead} d"); ax.grid(alpha=.3)
    axes[0].legend(loc="upper right")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def metric_vs_n(df: pd.DataFrame, y: str, label: str = "", ax=None, **kw):
    """Mean +- std over seeds of column ``y`` against N (log x)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    g = df.groupby("n_basins")[y].agg(["mean", "std", "count"]).reset_index().sort_values("n_basins")
    ax.errorbar(g["n_basins"], g["mean"], yerr=g["std"].fillna(0), marker="o", capsize=3, label=label or y, **kw)
    if g["n_basins"].nunique() > 1 and g["n_basins"].min() > 0:
        ax.set_xscale("log")
        ax.set_xticks(g["n_basins"]); ax.set_xticklabels(g["n_basins"])
    ax.set_xlabel("N pretraining basins"); ax.grid(alpha=.3)
    return ax
