"""Windowed single-target dataset, shared by training and evaluation (pretraining and fine-tuning).

Same windows as the reference ``StreamflowDataset`` (Cell 8): each basin is put on a gap-free daily
calendar (dates de-duplicated, re-indexed from its first to its last date), so a window spanning a
MISSING DATE contains NaN rows and is rejected by the finite-window check; statics are scaled once per
basin and repeated along the sequence -> input_size = len(features) + len(statics).

Differences (performance only, same values):
* all basins live in one float32 array; the window index is two numpy int32 arrays, not a list of tuples;
* ``__getitems__`` builds a whole batch with one fancy-index (the DataLoader calls it with the batch);
* items are ``(X, y, basin_idx, date_idx)`` - numeric instead of the reference's (date string, basin id)
  strings; ``basin_ids[basin_idx]`` and ``decode_dates(date_idx)`` give them back. The same 4-tuple is
  used for training and for evaluation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .scaling import apply_y_transform, transform_1col

_EPOCH = np.datetime64("1970-01-01", "D")


def _factorize_sorted(s: pd.Series):
    """Integer codes with lexicographically sorted basin ids (cheap for categoricals)."""
    cat = s if isinstance(s.dtype, pd.CategoricalDtype) else s.astype(str).astype("category")
    cats = np.asarray(cat.cat.categories.astype(str))
    order = np.argsort(cats, kind="stable")
    rank = np.empty(len(cats), np.int64)
    rank[order] = np.arange(len(cats))
    codes = rank[cat.cat.codes.to_numpy()]
    return codes, [str(c) for c in cats[order]]


def _date_days(s) -> np.ndarray:
    return pd.to_datetime(s).to_numpy().astype("datetime64[D]").astype(np.int64)


class StreamflowDataset(Dataset):
    def __init__(self, df, feature_cols, target_col, static_cols=None,
                 sequence_length=365, horizon=7,
                 scaler_X=None, scaler_static=None, scaler_y=None, y_transform="none",
                 freq="D", static_df: pd.DataFrame | None = None, allow_empty: bool = False):
        """``df``: long frame with basin_id, date, features, target (statics may be columns too, as in
        the reference). ``static_df``: optional table indexed by basin_id holding the statics instead."""
        if freq != "D":
            raise ValueError("only daily data (freq='D') is supported")
        self.feature_cols = list(feature_cols)
        self.target_col = target_col
        self.static_cols = list(static_cols) if static_cols else []
        self.seq, self.h = int(sequence_length), int(horizon)
        self.sX, self.sS, self.sY, self.y_transform = scaler_X, scaler_static, scaler_y, y_transform
        minlen = self.seq + self.h

        codes, uniques = _factorize_sorted(df["basin_id"])
        dates = _date_days(df["date"])
        order = np.lexsort((dates, codes))
        codes_o, dates_o = codes[order], dates[order]
        bounds = np.flatnonzero(np.diff(codes_o)) + 1
        starts = np.concatenate([[0], bounds]) if len(order) else np.array([], np.int64)
        ends = np.concatenate([bounds, [len(order)]]) if len(order) else np.array([], np.int64)

        feat_vals = df[self.feature_cols].to_numpy(np.float32)
        y_vals = df[self.target_col].to_numpy(np.float64)
        stat_in_df = self.static_cols and static_df is None
        stat_vals = df[self.static_cols].to_numpy(np.float64) if stat_in_df else None

        Xs, ys, S, ids, date0, offsets, wb, ws = [], [], [], [], [], [], [], []
        total = 0
        for a, b in zip(starts, ends):
            rows = order[a:b]
            d = dates_o[a:b]
            keep = np.r_[True, d[1:] != d[:-1]]                    # drop_duplicates("date"), keep first
            rows, d = rows[keep], d[keep]
            L = int(d[-1] - d[0] + 1)
            if L < minlen:
                continue
            pos = d - d[0]
            X = np.full((L, len(self.feature_cols)), np.nan, np.float32)
            X[pos] = feat_vals[rows]
            if self.sX is not None:
                X = self.sX.transform(X).astype(np.float32)          # NaN stays NaN
            yy = np.full(L, np.nan, np.float64)
            yy[pos] = y_vals[rows]
            y = apply_y_transform(yy, self.y_transform).astype(np.float32)
            if self.sY is not None:
                y = transform_1col(self.sY, y.reshape(-1, 1)).reshape(-1).astype(np.float32)
            bid = uniques[codes_o[a]]
            if self.static_cols:
                if stat_in_df:
                    # statics are constant per basin; ffill/bfill like the reference
                    xs = pd.DataFrame(stat_vals[rows]).ffill().bfill().iloc[0].to_numpy(np.float32)
                else:
                    xs = static_df.loc[bid, self.static_cols].to_numpy(np.float32)
                if not np.isfinite(xs).all():
                    continue
                if self.sS is not None:
                    xs = self.sS.transform(xs.reshape(1, -1)).reshape(-1).astype(np.float32)
                S.append(xs)
            v = np.isfinite(X).all(1) & np.isfinite(y)
            cs = np.concatenate([[0], np.cumsum(v, dtype=np.int64)])
            st = np.flatnonzero(cs[minlen:] - cs[:-minlen] == minlen)
            gi = len(ids)
            ids.append(bid); date0.append(int(d[0])); offsets.append(total)
            Xs.append(X); ys.append(y)
            wb.append(np.full(len(st), gi, np.int32)); ws.append(st.astype(np.int32))
            total += L

        self.basin_ids = ids
        self.basin_index = {b: i for i, b in enumerate(ids)}
        self.date0 = np.asarray(date0, np.int64)
        self.offsets = np.asarray(offsets, np.int64)
        self.X = np.concatenate(Xs) if Xs else np.zeros((0, len(self.feature_cols)), np.float32)
        self.y = np.concatenate(ys) if ys else np.zeros(0, np.float32)
        self.S = np.stack(S).astype(np.float32) if S else None
        self.win_basin = np.concatenate(wb) if wb else np.zeros(0, np.int32)
        self.win_start = np.concatenate(ws) if ws else np.zeros(0, np.int32)
        self.win_gstart = self.offsets[self.win_basin] + self.win_start if len(self.win_basin) else np.zeros(0, np.int64)
        self._seq_ar = np.arange(self.seq, dtype=np.int64)
        self._h_ar = np.arange(self.h, dtype=np.int64)
        if len(self.win_basin) == 0 and not allow_empty:
            raise RuntimeError("Dataset: no valid windows")

    # ------------------------------------------------------------------ API
    @property
    def input_size(self) -> int:
        return len(self.feature_cols) + len(self.static_cols)

    @property
    def index(self) -> np.ndarray:
        """(n_windows, 2) array of (basin position, start) - the reference's ``self.index``."""
        return np.stack([self.win_basin, self.win_start], 1)

    @property
    def nbytes(self) -> int:
        arrays = [self.X, self.y, self.win_basin, self.win_start, self.win_gstart]
        return int(sum(a.nbytes for a in arrays) + (self.S.nbytes if self.S is not None else 0))

    def __len__(self):
        return len(self.win_basin)

    def windows_per_basin(self) -> pd.Series:
        return pd.Series(np.bincount(self.win_basin, minlength=len(self.basin_ids)), index=self.basin_ids)

    def decode_dates(self, date_idx) -> pd.DatetimeIndex:
        """date_idx (days since 1970-01-01) -> dates of the first forecast day (reference ``ds``)."""
        return pd.DatetimeIndex(np.asarray(date_idx, np.int64).astype("datetime64[D]"))

    def __getitems__(self, idx):
        idx = np.asarray(idx, np.int64)
        g = self.win_gstart[idx]
        Xw = self.X[g[:, None] + self._seq_ar]                                   # (B, seq, F)
        b = self.win_basin[idx].astype(np.int64)
        if self.S is not None:
            st = np.broadcast_to(self.S[b][:, None, :], (len(idx), self.seq, self.S.shape[1]))
            Xw = np.concatenate([Xw, st], axis=2)
        yt = self.y[g[:, None] + self.seq + self._h_ar]                          # (B, h)
        didx = self.date0[b] + self.win_start[idx].astype(np.int64) + self.seq
        return (torch.from_numpy(np.ascontiguousarray(Xw, np.float32)), torch.from_numpy(yt),
                torch.from_numpy(b), torch.from_numpy(didx))

    def __getitem__(self, i):
        X, y, b, d = self.__getitems__([int(i)])
        return X[0], y[0], b[0], d[0]


class WindowBatchSampler(Sampler):
    """Batches of window indices as numpy arrays. Shuffle order depends only on (seed, epoch), so a
    resumed run sees exactly the batches it would have seen without the interruption."""

    def __init__(self, n: int, batch_size: int, shuffle: bool, drop_last: bool, seed: int = 0):
        self.n, self.bs, self.shuffle, self.drop_last, self.seed = n, int(batch_size), shuffle, drop_last, seed
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self):
        return self.n // self.bs if self.drop_last else -(-self.n // self.bs)

    def __iter__(self):
        if self.shuffle:
            perm = np.random.default_rng([self.seed, self.epoch]).permutation(self.n)
        else:
            perm = np.arange(self.n)
        for k in range(len(self)):
            yield perm[k * self.bs:(k + 1) * self.bs]


def _collate_batched(batch):
    return batch


def make_loader(ds: StreamflowDataset, batch_size: int, shuffle: bool, drop_last: bool, seed: int = 0,
                num_workers: int = 0, pin_memory: bool = False) -> DataLoader:
    sampler = WindowBatchSampler(len(ds), batch_size, shuffle, drop_last, seed)
    # own generator: creating an iterator must not consume the global torch RNG (used by dropout),
    # otherwise a resumed run would see different dropout masks than an uninterrupted one
    kw = dict(num_workers=num_workers, pin_memory=pin_memory, collate_fn=_collate_batched,
              generator=torch.Generator().manual_seed(int(seed)))
    if num_workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=4)
    return DataLoader(ds, batch_sampler=sampler, **kw)


def batch_bytes(ds: StreamflowDataset, batch_size: int) -> int:
    return int(batch_size * (ds.seq * ds.input_size + ds.h + 2) * 4)
