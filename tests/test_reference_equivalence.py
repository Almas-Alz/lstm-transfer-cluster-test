"""The package must reproduce the reference (Colab) implementations: Dataset windows, loss, scalers,
model parameter names, coverage filter."""
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from lstm_transfer_cluster_test import constants as C
from lstm_transfer_cluster_test import prepare as P
from lstm_transfer_cluster_test.dataset import StreamflowDataset, make_loader
from lstm_transfer_cluster_test.losses import NSEStarLoss, smooth_joint_nse_star_loss
from lstm_transfer_cluster_test.model import LSTMStreamflow
from lstm_transfer_cluster_test.scaling import compute_basin_std, fit_scalers, fit_scalers_large
from tests.fixtures import reference_impl as R
from tests.fixtures.synthetic import long_frame

F, T, S = C.FEATURES, C.TARGET, C.STATIC


def _scalers(df):
    sX = StandardScaler().fit(df.dropna(subset=F + [T])[F].to_numpy())
    sS = StandardScaler().fit(df[S].to_numpy())
    sY = StandardScaler().fit(df.dropna(subset=F + [T])[[T]].to_numpy())
    return sX, sS, sY


@pytest.mark.parametrize("seq,h", [(30, 7), (10, 3)])
def test_dataset_windows_match_reference(seq, h):
    df = long_frame(n_basins=3, days=300, nan_frac=0.002, drop_dates=4)
    sX, sS, sY = _scalers(df)
    ref = R.StreamflowDataset(df, F, T, S, seq, h, sX, sS, sY, "none")
    ds = StreamflowDataset(df, F, T, S, seq, h, sX, sS, sY, "none")
    assert len(ds) == len(ref) > 0
    assert ds.input_size == len(F) + len(S) == 13
    assert [tuple(x) for x in ds.index] == [tuple(x) for x in ref.index]
    X, y, b, d = ds.__getitems__(np.arange(len(ds)))
    dates = ds.decode_dates(d.numpy())
    for i in range(len(ref)):
        Xr, yr, dsr, bidr = ref[i]
        np.testing.assert_allclose(X[i].numpy(), Xr.numpy(), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(y[i].numpy(), yr.numpy(), rtol=1e-6, atol=1e-6)
        assert ds.basin_ids[int(b[i])] == bidr
        assert dates[i].strftime("%Y-%m-%d") == dsr


def test_dataset_calendar_gap_breaks_windows():
    """A missing DATE (absent row) must break windows like a NaN does (gap-free calendar)."""
    df = long_frame(n_basins=1, days=120, nan_frac=0.0, drop_dates=0)
    df = df[df["date"] != pd.Timestamp("2000-02-15")]           # one absent day, no NaNs anywhere
    ds = StreamflowDataset(df, F, T, S, 10, 3)
    starts = ds.index[:, 1]
    gap = (pd.Timestamp("2000-02-15") - pd.Timestamp("2000-01-01")).days
    for st in starts:
        assert not (st <= gap < st + 13), f"window starting at {st} spans the missing date"
    assert len(ds) == len(R.StreamflowDataset(df, F, T, S, 10, 3))


def test_static_df_equals_static_columns():
    df = long_frame(n_basins=3, days=200)
    sX, sS, sY = _scalers(df)
    st = df.groupby("basin_id")[S].first()
    a = StreamflowDataset(df, F, T, S, 30, 7, sX, sS, sY)
    b = StreamflowDataset(df.drop(columns=S), F, T, S, 30, 7, sX, sS, sY, static_df=st)
    xa, *_ = a.__getitems__(np.arange(len(a)))
    xb, *_ = b.__getitems__(np.arange(len(b)))
    assert torch.equal(xa, xb)


def test_loss_matches_reference():
    g = torch.Generator().manual_seed(0)
    ids = ["camels_a", "camelsgb_b", "camelscl_c", "camels_d"]
    std = {"camels_a": 1.3, "camelsgb_b": 0.2, "camelscl_c": 0.0, "camels_d": 2.0}
    bidx = torch.tensor([0, 1, 1, 2, 0, 3, 3, 3, 1, 0])
    yhat = torch.randn(10, 7, generator=g)
    y = torch.randn(10, 7, generator=g)
    ref = smooth_joint_nse_star_loss(yhat, y, [ids[i] for i in bidx], std, 0.1)
    ref_nb = R.smooth_joint_nse_star_loss(yhat, y, [ids[i] for i in bidx], std, 0.1)
    vec = NSEStarLoss(ids, std, 0.1)(yhat, y, bidx)
    assert torch.allclose(ref, ref_nb)
    assert torch.allclose(vec, ref, rtol=1e-6, atol=1e-7)


def test_scalers_match_reference():
    df = long_frame(n_basins=4, days=500, nan_frac=0.05, drop_dates=4)
    sx_r, ss_r, sy_r = R.fit_scalers(df, F, S, T, "standard", "standard", "none", "none")
    sx_p, ss_p, sy_p = fit_scalers(df, F, S, T, "standard", "standard", "none", "none")
    st = df.groupby("basin_id")[S].first()
    sx_l, ss_l, sy_l = fit_scalers_large(df.drop(columns=S), st, F, S, T, "standard", "standard", "none", "none",
                                         chunk_rows=333)
    for a, b in ((sx_r, sx_p), (sx_r, sx_l), (ss_r, ss_p), (ss_r, ss_l)):
        np.testing.assert_allclose(a.mean_, b.mean_, rtol=1e-9)
        np.testing.assert_allclose(a.scale_, b.scale_, rtol=1e-7)
    assert sy_r is None and sy_p is None and sy_l is None
    std_r, _ = R.compute_basin_std(df, T)
    std_p, _ = compute_basin_std(df, T)
    assert std_r.keys() == std_p.keys()
    for k in std_r:
        assert std_p[k] == pytest.approx(std_r[k], rel=1e-12)


def test_model_identical_to_reference():
    m = LSTMStreamflow(13, 64, 2, 7, 0.2)
    r = R.LSTMStreamflow(13, 64, 2, 7, 0.2)
    assert list(m.state_dict().keys()) == list(r.state_dict().keys())
    assert all(m.state_dict()[k].shape == r.state_dict()[k].shape for k in r.state_dict())
    r.load_state_dict(m.state_dict(), strict=True)
    m.eval(); r.eval()
    x = torch.randn(5, 30, 13)
    assert torch.equal(m(x), r(x))
    assert m.lstm_shared.input_size == 13


def test_coverage_filter_matches_reference(prepared, data_root):
    root, _ = data_root
    out, _, info = prepared
    filt = P.read_filter(out).set_index("basin_id")
    base = root / "Caravan-Jan25-csv"
    for b in filt.index:
        ref = R.basin_passes_coverage(str(base), b, F, T, C.REGION_SPLITS, C.FILTER_SEQ_LEN, C.FILTER_HORIZON,
                                      (C.COV_TRAIN, C.COV_VAL, C.COV_TEST), (C.MIN_WIN_TRAIN, C.MIN_WIN_VAL, C.MIN_WIN_TEST))
        assert bool(filt.loc[b, "passed"]) == ref, b


def test_loader_is_deterministic_per_epoch():
    df = long_frame(n_basins=2, days=300)
    ds = StreamflowDataset(df, F, T, S, 30, 7)
    a = make_loader(ds, 16, shuffle=True, drop_last=True, seed=3)
    b = make_loader(ds, 16, shuffle=True, drop_last=True, seed=3)
    a.batch_sampler.set_epoch(2); b.batch_sampler.set_epoch(2)
    for (x1, *_), (x2, *_) in zip(a, b):
        assert torch.equal(x1, x2)
    b.batch_sampler.set_epoch(3)
    assert not torch.equal(next(iter(a))[0], next(iter(b))[0])
