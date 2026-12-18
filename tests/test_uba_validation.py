"""UBA data checks (before fine-tuning) catch broken inputs with a clear message."""
import pandas as pd
import pytest

from lstm_transfer_cluster_test import constants as C
from lstm_transfer_cluster_test import uba as U
from tests.fixtures.synthetic import make_uba


def _validate(d, **kw):
    dyn, attrs, files = U.load_uba_csvs(d)
    return U.validate_uba(dyn, attrs, C.FEATURES, C.STATIC, C.TARGET, C.UBA_SPLIT, C.EXCLUDE_YEARS,
                          C.SEQ_LEN, C.HORIZON, batch=C.FT_BATCH, files=files, **kw)


def test_good_data_passes(tmp_path):
    rep = _validate(make_uba(tmp_path))
    assert rep.errors == []
    rep.raise_if_errors()
    assert any("2003" in w for w in rep.warnings)            # 32-day gap in a used year is reported
    py = rep.per_year
    assert py is not None and len(py) > 0


def test_missing_column(tmp_path):
    rep = _validate(make_uba(tmp_path, drop_columns=["snow_depth_water_equivalent_mean"]))
    assert any("snow_depth_water_equivalent_mean" in e for e in rep.errors)
    with pytest.raises(U.UbaDataError, match="snow_depth_water_equivalent_mean"):
        rep.raise_if_errors()


def test_two_attribute_rows(tmp_path):
    rep = _validate(make_uba(tmp_path, n_attr_rows=2))
    assert any("ровно одна строка" in e for e in rep.errors)


def test_nan_static_and_duplicate_dates(tmp_path):
    d = make_uba(tmp_path)
    a = pd.read_csv(d / "attributes.csv"); a.loc[0, "area"] = None; a.to_csv(d / "attributes.csv", index=False)
    dyn = pd.read_csv(d / "dynamic_forcings.csv")
    pd.concat([dyn, dyn.iloc[[10]]]).to_csv(d / "dynamic_forcings.csv", index=False)
    rep = _validate(d)
    assert any("area" in e for e in rep.errors)
    assert any("повторяющиеся даты" in e for e in rep.errors)


def test_split_without_data(tmp_path):
    rep = _validate(make_uba(tmp_path, start="2012-01-01"))     # no train years at all
    assert rep.errors


def test_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="uba_dir"):
        U.load_uba_csvs(tmp_path / "nowhere")


def test_column_map(tmp_path):
    d = make_uba(tmp_path)
    dyn = pd.read_csv(d / "dynamic_forcings.csv").rename(columns={"streamflow": "Q_mm"})
    dyn.to_csv(d / "dynamic_forcings.csv", index=False)
    assert _validate(d).errors
    dyn2, attrs, _ = U.load_uba_csvs(d, column_map={"Q_mm": "streamflow"})
    assert "streamflow" in dyn2.columns
