"""Data preparation on the synthetic Caravan tree: filter, Parquet content, nested samples."""
import random

import numpy as np
import pandas as pd
import pytest

from lstm_transfer_cluster_test import constants as C
from lstm_transfer_cluster_test import data as D
from lstm_transfer_cluster_test import prepare as P
from tests.conftest import SAMPLE_SIZES


def test_filter_results(prepared):
    out, meta, info = prepared
    filt = P.read_filter(out).set_index("basin_id")
    assert "camels_nostatic" not in filt.index                       # NaN static -> not a candidate
    assert not filt.loc["camels_bad_cov", "passed"]
    assert filt.loc["camels_bad_cov", "reason"].startswith("val: cov")
    assert sorted(filt.index[filt["passed"]]) == info["good"]
    assert meta["n_passed"] == len(info["good"])


def test_parquet_equals_csv_rows(prepared, data_root):
    root, _ = data_root
    out, _, _ = prepared
    b = "camels_gaps"
    dyn = D.read_dynamic(out, [b])
    csv = pd.read_csv(root / "Caravan-Jan25-csv" / "timeseries" / "csv" / "camels" / f"{b}.csv", parse_dates=["date"])
    s = C.REGION_SPLITS["camels"]
    csv = csv[(csv["date"] >= s["train"][0]) & (csv["date"] <= s["test"][1])].sort_values("date").reset_index(drop=True)
    dyn = dyn.sort_values("date").reset_index(drop=True)
    assert len(dyn) == len(csv)
    assert (dyn["date"].to_numpy() == csv["date"].to_numpy()).all()
    for c in C.FEATURES + [C.TARGET]:
        np.testing.assert_allclose(dyn[c].to_numpy(np.float64), csv[c].to_numpy(np.float64), rtol=1e-6, atol=1e-5)
    assert dyn[C.TARGET].isna().sum() == csv[C.TARGET].isna().sum() > 0   # NaN rows are kept
    st = D.read_static(out, [b])
    assert list(st.columns) == C.STATIC and len(st) == 1


def test_samples_nested_and_reference_rule(prepared):
    out, _, info = prepared
    samples = [P.load_sample(out, n) for n in SAMPLE_SIZES]
    for small, big in zip(samples, samples[1:]):
        assert set(small) < set(big)
    # reference rule (sample_eligible_global): shuffle the sorted candidate pool, first N that pass
    filt = P.read_filter(out)
    cands = sorted(filt["basin_id"])
    random.Random(C.SAMPLE_SEED).shuffle(cands)
    passed = set(filt.loc[filt["passed"], "basin_id"])
    for n, s in zip(SAMPLE_SIZES, samples):
        assert s == sorted([b for b in cands if b in passed][:n])
    # deterministic and buildable for any N without raw CSVs
    assert P.make_nested_sample(out, 6) == P.make_nested_sample(out, 6)
    assert set(P.make_nested_sample(out, 6)) < set(samples[-1])
    with pytest.raises(ValueError):
        P.make_nested_sample(out, len(info["good"]) + 1)


def test_prepare_is_skipped_when_up_to_date(prepared, data_root):
    root, _ = data_root
    out, _, _ = prepared
    meta = P.run_prepare(root / "Caravan-Jan25-csv", out, workers=1, sample_sizes=SAMPLE_SIZES)
    assert meta.get("skipped") is True


def test_split_assignment(prepared):
    out, _, info = prepared
    dyn = D.read_dynamic(out, info["good"][:3])
    frames = D.split_frames(dyn, C.REGION_SPLITS)
    for nm, f in frames.items():
        for r, g in f.groupby(f["basin_id"].astype(str).str.split("_").str[0]):
            lo, hi = C.REGION_SPLITS[r][nm]
            assert g["date"].min() >= pd.Timestamp(lo) and g["date"].max() <= pd.Timestamp(hi)
