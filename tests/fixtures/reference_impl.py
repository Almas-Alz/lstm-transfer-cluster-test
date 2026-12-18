"""Verbatim copies of reference functions from notebooks/reference/LSTM_Transfer pretraining.ipynb
(cells "Cell 5", "Cell 7", "Cell 8"), used only to check that the package reproduces them.
Do not edit: regenerate from the notebook if the reference changes."""
# ruff: noqa
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from torch.utils.data import Dataset

def _count_valid_windows(v, L):
    v = np.asarray(v, bool)
    if v.size < L or not v.any(): return 0
    edges  = np.diff(np.concatenate(([0], v.view(np.int8), [0])))
    starts = np.flatnonzero(edges == 1); ends = np.flatnonzero(edges == -1)
    return int(np.maximum((ends - starts) - L + 1, 0).sum())


def basin_passes_coverage(base, b, feature_cols, target_col, region_splits,
                          seq_len, horizon, cov, min_win):
    region = b.split("_")[0]
    if region not in region_splits: return False
    fp = os.path.join(base, "timeseries", "csv", region, f"{b}.csv")
    if not os.path.exists(fp): return False
    try:
        d = pd.read_csv(fp, parse_dates=["date"]); s = region_splits[region]
        d["split"] = None
        for nm in ["train","val","test"]:
            d.loc[(d["date"]>=s[nm][0]) & (d["date"]<=s[nm][1]), "split"] = nm
        d = d[d["split"].notna()].sort_values("date").reset_index(drop=True)
        minlen = seq_len + horizon
        for nm, cthr, mwin in zip(["train","val","test"], cov, min_win):
            ds = d[d["split"]==nm]
            if len(ds) == 0: return False
            if ds[[target_col]].notna().all(axis=1).mean() < cthr: return False
            if len(ds) < minlen: return False
            Xok = np.isfinite(ds[feature_cols].to_numpy(np.float64)).all(1)
            yok = np.isfinite(ds[target_col].to_numpy(np.float64))
            if _count_valid_windows(Xok & yok, minlen) < mwin: return False
        return True
    except Exception:
        return False


def make_scaler(kind):
    kind = (kind or "none").lower()
    return {"none":None,"standard":StandardScaler(),
            "robust":RobustScaler(quantile_range=(10,90)),"minmax":MinMaxScaler()}[kind]

def apply_y_transform(a, mode):
    a = np.asarray(a, np.float64)
    return a if (mode or "none")=="none" else np.log1p(np.maximum(a,0.0))

def invert_y_transform(a, mode):
    a = np.asarray(a, np.float64)
    return a if (mode or "none")=="none" else np.expm1(a)

def fit_scalers(train_df, feats, stats, target, x_kind, s_kind, y_kind, y_tr):
    d = train_df.dropna(subset=feats+[target]).copy()
    if len(d)==0: raise ValueError("no data for scalers")
    sX = make_scaler(x_kind);  sX and sX.fit(d[feats].to_numpy())
    sS = None
    if stats:
        ds = train_df.dropna(subset=stats).copy(); sS = make_scaler(s_kind); sS and sS.fit(ds[stats].to_numpy())
    sY = make_scaler(y_kind);  sY and sY.fit(apply_y_transform(d[[target]].to_numpy(), y_tr))
    return sX, sS, sY


def compute_basin_std(train_df, target, eps=0.1, y_tr="none"):
    d = train_df[["basin_id", target]].dropna().copy()
    d["_y"] = apply_y_transform(d[target].to_numpy(np.float64), y_tr)
    std = d.groupby("basin_id")["_y"].std(ddof=0).to_dict()
    for k,v in list(std.items()):
        if not np.isfinite(v) or v<1e-12: std[k]=0.0
    return std, float(eps)


def transform_1col(s, a): return a if s is None else s.transform(a)
def inverse_1col(s, a):   return a if s is None else s.inverse_transform(a)

class StreamflowDataset(Dataset):
    """Single-target windowed dataset. Static features are repeated across the sequence and
    concatenated to the dynamic inputs, so input_size = len(features)+len(static).
    Each basin is reindexed onto a gap-free daily calendar, so any window that would span a
    MISSING DATE (an absent row, not a NaN) now contains NaN rows and is rejected by the same
    finite-window check. Windows are therefore contiguous in calendar time, not just in rows."""
    def __init__(self, df, feature_cols, target_col, static_cols=None,
                 sequence_length=365, horizon=7,
                 scaler_X=None, scaler_static=None, scaler_y=None, y_transform="none",
                 freq="D"):
        self.feature_cols=list(feature_cols); self.target_col=target_col
        self.static_cols=list(static_cols) if static_cols else []
        self.seq=int(sequence_length); self.h=int(horizon); self.freq=freq
        self.sX=scaler_X; self.sS=scaler_static; self.sY=scaler_y; self.y_transform=y_transform
        d = df.copy(); d["date"]=pd.to_datetime(d["date"])
        d = d.sort_values(["basin_id","date"]).reset_index(drop=True)
        self.groups=[]; self.index=[]; minlen=self.seq+self.h
        for bid, g in d.groupby("basin_id", sort=False):
            # gap-free daily calendar: dedupe dates, then reindex min..max at `freq`
            g = g.drop_duplicates("date").set_index("date").sort_index()
            g = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq=self.freq))
            if len(g) < minlen: continue
            X = g[self.feature_cols].to_numpy(np.float32)
            if self.sX is not None: X = self.sX.transform(X).astype(np.float32)   # NaN stays NaN
            y = apply_y_transform(g[self.target_col].to_numpy(np.float64), self.y_transform).astype(np.float32)
            if self.sY is not None: y = transform_1col(self.sY, y.reshape(-1,1)).reshape(-1).astype(np.float32)
            dates = g.index.to_numpy("datetime64[ns]")
            if self.static_cols:
                # statics are constant per basin; fill so an inserted gap row can't poison them
                xs = g[self.static_cols].ffill().bfill().iloc[0].to_numpy(np.float32)
                if not np.isfinite(xs).all(): continue
                if self.sS is not None: xs = self.sS.transform(xs.reshape(1,-1)).reshape(-1).astype(np.float32)
            else: xs = None
            self.groups.append((X, xs, y, dates, bid)); gi=len(self.groups)-1
            v = np.isfinite(X).all(1) & np.isfinite(y)
            for st in range(len(g)-minlen+1):
                if v[st:st+minlen].all(): self.index.append((gi, st))
        if not self.index: raise RuntimeError("Dataset: no valid windows")
    def __len__(self): return len(self.index)
    def __getitem__(self, i):
        gi, st = self.index[i]; X, xs, y, dates, bid = self.groups[gi]
        Xw = X[st:st+self.seq]
        if xs is not None:
            Xc = np.concatenate([Xw, np.repeat(xs[None,:], self.seq, 0)], 1).astype(np.float32)
        else: Xc = Xw.astype(np.float32)
        yt = y[st+self.seq : st+self.seq+self.h].astype(np.float32)
        ds = pd.Timestamp(dates[st+self.seq]).strftime("%Y-%m-%d")
        return torch.from_numpy(Xc), torch.from_numpy(yt), ds, bid


class LSTMStreamflow(nn.Module):
    """Your MTL architecture with the auxiliary (SWE) branch removed."""
    def __init__(self, input_size, hidden_size, num_layers, horizon, dropout=0.2):
        super().__init__()
        self.horizon=horizon
        self.lstm_shared = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True,
                                   dropout=dropout if num_layers>1 else 0.0)
        th = max(4, hidden_size//2)
        self.lstm_stream = nn.LSTM(hidden_size, th, 1, batch_first=True)
        self.head_stream = nn.Linear(th, horizon)
    def forward(self, x):
        sh,_ = self.lstm_shared(x); ss,_ = self.lstm_stream(sh)
        return self.head_stream(ss[:,-1,:])


def smooth_joint_nse_star_loss(yhat, y, basin_ids, basin_std, eps=0.1):
    if yhat.ndim==1: yhat=yhat.unsqueeze(1); y=y.unsqueeze(1)
    fallback = float(np.median([v for v in basin_std.values() if np.isfinite(v)]))
    w = torch.tensor([1.0/((float(basin_std.get(b,fallback))+eps)**2) for b in basin_ids],
                     device=yhat.device, dtype=yhat.dtype).unsqueeze(1)
    per = (w*(yhat-y)**2).mean(dim=1)
    groups = {}
    for i,b in enumerate(basin_ids): groups.setdefault(b,[]).append(i)
    return torch.stack([per[idx].mean() for idx in groups.values()]).mean()
