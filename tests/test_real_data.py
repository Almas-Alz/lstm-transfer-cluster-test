"""Checks against the Colab logs on the REAL prepared data (pytest -m data). Skipped without data."""
import numpy as np
import pytest

from lstm_transfer_cluster_test import constants as C
from lstm_transfer_cluster_test import data as D
from lstm_transfer_cluster_test import prepare as P
from lstm_transfer_cluster_test import uba as U
from lstm_transfer_cluster_test.dataset import StreamflowDataset
from lstm_transfer_cluster_test.scaling import compute_basin_std
from lstm_transfer_cluster_test.settings import load_settings

pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def real():
    s = load_settings()
    prepared = P.default_prepared_dir(s.prepared_root)
    if not (prepared / P.DYNAMIC_FILE).exists():
        pytest.skip(f"no prepared data in {prepared}")
    return s, prepared


def test_n300_matches_colab(real):
    _, prepared = real
    basins = P.load_sample(prepared, 300, 42)
    assert P.region_counts(basins) == {"camels": 82, "camelsgb": 61, "camelsaus": 23, "camelsbr": 98, "camelscl": 36}
    frames = D.split_frames(D.read_dynamic(prepared, basins), C.REGION_SPLITS)
    assert [len(frames[k]) for k in C.SPLITS] == [2298098, 219264, 842103]       # Colab log
    st = D.read_static(prepared, basins)
    n = [len(StreamflowDataset(frames[k], C.FEATURES, C.TARGET, C.STATIC, C.SEQ_LEN, C.HORIZON, static_df=st))
         for k in ("train", "val")]
    assert n == [2149107, 202590]                                                 # Colab log


def test_samples_nested(real):
    _, prepared = real
    s = [set(P.load_sample(prepared, n, 42)) for n in C.SAMPLE_SIZES]
    assert all(a < b for a, b in zip(s, s[1:]))


def test_uba_matches_colab(real):
    s, _ = real
    if not (s.uba_dir / "dynamic_forcings.csv").exists():
        pytest.skip("no UBA data")
    dyn, attrs, files = U.load_uba_csvs(s.uba_dir, s.uba_column_map)
    rep = U.validate_uba(dyn, attrs, C.FEATURES, C.STATIC, C.TARGET, C.UBA_SPLIT, C.EXCLUDE_YEARS, C.SEQ_LEN,
                         C.HORIZON, batch=C.FT_BATCH, files=files)
    assert rep.errors == []
    df = U.assign_split(U.build_uba_frame(dyn, attrs, C.FEATURES, C.STATIC, C.TARGET, C.UBA_BASIN_ID,
                                          C.EXCLUDE_YEARS), C.UBA_SPLIT)
    assert len(dyn) == 11101
    fr = {k: df[df["split"] == k] for k in C.SPLITS}
    assert [len(fr[k]) for k in C.SPLITS] == [6177, 731, 3288]
    assert [len(StreamflowDataset(fr[k], C.FEATURES, C.TARGET, C.STATIC, C.SEQ_LEN, C.HORIZON))
            for k in ("train", "val")] == [6105, 695]
    std, _ = compute_basin_std(fr["train"], C.TARGET)
    assert std[C.UBA_BASIN_ID] == pytest.approx(2.418341020795389, rel=1e-12)
