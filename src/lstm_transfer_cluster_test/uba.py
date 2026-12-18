"""UBA-KZ fine-tuning data: the user's own CSVs in ``<uba_dir>`` (NOT Caravan ``ubakz``).

    dynamic_forcings.csv : date + dynamic features + streamflow (mm/d), daily
    attributes.csv       : exactly one row with the static attributes

``load_uba_csvs`` reads them (optional column renaming from settings ``uba.column_map``),
``validate_uba`` checks them before any training and explains problems in plain words,
``build_uba_frame`` / ``assign_split`` are the reference Cells 7-8.
Nothing here modifies or replaces data; suspicious values only produce warnings.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DYNAMIC_CSV, ATTRIBUTES_CSV = "dynamic_forcings.csv", "attributes.csv"


class UbaDataError(ValueError):
    """The UBA files cannot be used as they are (message lists every problem found)."""


@dataclass
class UbaReport:
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    info: dict = field(default_factory=dict)
    per_year: pd.DataFrame | None = None
    ranges: pd.DataFrame | None = None
    statics: pd.DataFrame | None = None

    def raise_if_errors(self):
        if self.errors:
            raise UbaDataError("Данные UBA не прошли проверку:\n  - " + "\n  - ".join(self.errors))

    def to_dict(self) -> dict:
        def _df(d):
            return None if d is None else d.reset_index().to_dict(orient="records")
        return {"errors": self.errors, "warnings": self.warnings, "info": self.info,
                "per_year": _df(self.per_year), "ranges": _df(self.ranges), "statics": _df(self.statics)}

    def print_summary(self):
        i = self.info
        print(f"UBA: {i.get('dynamic_csv')}\n     {i.get('attributes_csv')}")
        print(f"rows {i.get('rows')} | period {i.get('date_min')} .. {i.get('date_max')} | "
              f"missing calendar days {i.get('missing_days')} | gauge_lat {i.get('gauge_lat')}")
        if self.errors:
            print("\nОШИБКИ:\n  - " + "\n  - ".join(self.errors))
        if self.warnings:
            print("\nПредупреждения (данные не изменялись):\n  - " + "\n  - ".join(self.warnings))
        if not self.errors and not self.warnings:
            print("проверка пройдена без замечаний")


def load_uba_csvs(uba_dir, column_map: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Read both CSVs as they are (dates parsed later, during validation)."""
    uba_dir = Path(uba_dir)
    paths = {"dynamic_csv": uba_dir / DYNAMIC_CSV, "attributes_csv": uba_dir / ATTRIBUTES_CSV}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Нет файлов UBA: {missing}. Ожидается папка с {DYNAMIC_CSV} и {ATTRIBUTES_CSV}; "
            "путь задаётся paths.uba_dir в config/settings.yaml (или переменной UBA_DIR).")
    dyn = pd.read_csv(paths["dynamic_csv"])
    attrs = pd.read_csv(paths["attributes_csv"])
    if column_map:
        dyn = dyn.rename(columns=column_map)
        attrs = attrs.rename(columns=column_map)
    return dyn, attrs, {k: str(v) for k, v in paths.items()}


def _split_of_year(year: int, split: dict) -> str:
    names = []
    for nm, (a, b) in split.items():
        if pd.Timestamp(a).year <= year <= pd.Timestamp(b).year:
            names.append(nm)
    return "/".join(names) if names else "-"


def count_windows(dates: pd.Series, valid: np.ndarray, minlen: int) -> int:
    """Windows the dataset would build: calendar re-indexed min..max, all minlen days finite."""
    if len(dates) == 0:
        return 0
    d = pd.to_datetime(dates).to_numpy().astype("datetime64[D]").astype(np.int64)
    order = np.argsort(d, kind="stable")
    d, valid = d[order], np.asarray(valid, bool)[order]
    keep = np.r_[True, d[1:] != d[:-1]]
    d, valid = d[keep], valid[keep]
    L = int(d[-1] - d[0] + 1)
    if L < minlen:
        return 0
    v = np.zeros(L, bool)
    v[d - d[0]] = valid
    cs = np.concatenate([[0], np.cumsum(v)])
    return int(np.sum(cs[minlen:] - cs[:-minlen] == minlen))


def validate_uba(dyn: pd.DataFrame, attrs: pd.DataFrame, features, statics, target, split: dict,
                 exclude_years, seq_len: int, horizon: int, batch: int | None = None,
                 pretrain_ranges: dict | None = None, files: dict | None = None) -> UbaReport:
    rep = UbaReport(info=dict(files or {}))
    need = list(features) + [target]

    # ---- columns
    if "date" not in dyn.columns:
        rep.errors.append(f"{DYNAMIC_CSV}: нет столбца 'date'. Есть: {list(dyn.columns)}")
    miss = [c for c in need if c not in dyn.columns]
    if miss:
        rep.errors.append(f"{DYNAMIC_CSV}: нет столбцов {miss}. Модель ожидает {need} "
                          f"(из feature_static_config.json pretrain-run). Есть: {list(dyn.columns)}. "
                          "Если в файле другие имена, задайте соответствие uba.column_map в config/settings.yaml.")
    if len(attrs) != 1:
        rep.errors.append(f"{ATTRIBUTES_CSV}: должна быть ровно одна строка (один бассейн), а их {len(attrs)}.")
    miss_s = [c for c in statics if c not in attrs.columns]
    if miss_s:
        rep.errors.append(f"{ATTRIBUTES_CSV}: нет статиков {miss_s}. Модель ожидает {list(statics)}. "
                          f"Есть: {list(attrs.columns)}.")
    if rep.errors:
        return rep

    # ---- values
    row = attrs.iloc[0]
    bad_s = [c for c in statics if not np.isfinite(pd.to_numeric(row[c], errors="coerce"))]
    if bad_s:
        rep.errors.append(f"{ATTRIBUTES_CSV}: пустые или нечисловые статики {bad_s}: {row[bad_s].to_dict()}")
    dates = pd.to_datetime(dyn["date"], errors="coerce")
    if dates.isna().any():
        bad = dyn.loc[dates.isna(), "date"].head(5).to_dict()
        rep.errors.append(f"{DYNAMIC_CSV}: {int(dates.isna().sum())} нераспознанных дат, например (строка: значение) {bad}")
    dup = dates[dates.duplicated(keep=False) & dates.notna()]
    if len(dup):
        rep.errors.append(f"{DYNAMIC_CSV}: повторяющиеся даты ({dup.nunique()}), например {sorted(dup.dt.date.unique())[:5]}")
    num = dyn[need].apply(pd.to_numeric, errors="coerce")
    nonnum = {c: int((num[c].isna() & dyn[c].notna()).sum()) for c in need}
    nonnum = {c: n for c, n in nonnum.items() if n}
    if nonnum:
        rep.errors.append(f"{DYNAMIC_CSV}: нечисловые значения в столбцах {nonnum}")
    if rep.errors:
        return rep

    rep.info.update({"rows": int(len(dyn)), "date_min": str(dates.min().date()), "date_max": str(dates.max().date()),
                     "gauge_lat": float(row["gauge_lat"]) if "gauge_lat" in attrs.columns else None})
    full = pd.date_range(dates.min(), dates.max(), freq="D")
    present = set(dates.dt.normalize())
    missing_days = pd.DatetimeIndex([d for d in full if d not in present])
    rep.info["missing_days"] = int(len(missing_days))

    # ---- per-year table
    years = range(dates.min().year, dates.max().year + 1)
    yr = dates.dt.year
    rows = []
    for y in years:
        m = (yr == y).to_numpy()
        first, last = max(pd.Timestamp(y, 1, 1), dates.min()), min(pd.Timestamp(y, 12, 31), dates.max())
        expected = (last - first).days + 1
        rec = {"year": y, "rows": int(m.sum()), "expected_days": expected,
               "missing_days": int(expected - m.sum()), "excluded": y in set(exclude_years),
               "split": "-" if y in set(exclude_years) else _split_of_year(y, split)}
        for c in need:
            rec[f"nan_{c}"] = int(num.loc[m, c].isna().sum())
        rows.append(rec)
    rep.per_year = pd.DataFrame(rows).set_index("year")
    nan_cols = [c for c in rep.per_year.columns if c.startswith("nan_")]
    rep.per_year["nan_total"] = rep.per_year[nan_cols].sum(axis=1)
    rep.per_year = rep.per_year.drop(columns=[c for c in nan_cols if rep.per_year[c].sum() == 0])

    gaps = rep.per_year[(rep.per_year["missing_days"] > 0) & ~rep.per_year["excluded"] & (rep.per_year["split"] != "-")]
    if len(gaps):
        rep.warnings.append("пропущенные даты в используемых годах (окна через пропуск отбрасываются, как в эталоне): "
                            + ", ".join(f"{y}: {n} дн." for y, n in gaps["missing_days"].items()))
    nan_used = rep.per_year[~rep.per_year["excluded"] & (rep.per_year["split"] != "-") & (rep.per_year["nan_total"] > 0)]
    if len(nan_used):
        rep.warnings.append("NaN в используемых годах: " + ", ".join(f"{y}: {n}" for y, n in nan_used["nan_total"].items()))

    # ---- splits / windows after exclusion
    keep = ~yr.isin(list(exclude_years))
    valid = num[need].notna().all(axis=1).to_numpy() & np.isfinite(num[need].to_numpy(np.float64)).all(axis=1)
    minlen = int(seq_len) + int(horizon)
    rep.info["splits"] = {}
    for nm, (a, b) in split.items():
        m = (keep & (dates >= a) & (dates <= b)).to_numpy()
        nwin = count_windows(dates[m], valid[m], minlen)
        rep.info["splits"][nm] = {"rows": int(m.sum()), "windows": nwin, "from": a, "to": b}
        if m.sum() == 0:
            rep.errors.append(f"сплит {nm} ({a}..{b}) пуст после исключения лет {list(exclude_years)}")
        elif nwin == 0:
            rep.errors.append(f"сплит {nm}: нет ни одного окна из {minlen} непрерывных дней без NaN")
    tr = rep.info["splits"].get("train", {}).get("windows", 0)
    if batch and 0 < tr < batch:
        rep.errors.append(f"train: {tr} окон меньше batch {batch} - с drop_last не будет ни одного шага")

    # ---- ranges vs pretraining (unit sanity)
    used = num[keep.to_numpy() & dates.between(min(a for a, _ in split.values()), max(b for _, b in split.values())).to_numpy()]
    pre_dyn = (pretrain_ranges or {}).get("dynamic", {})
    rrows = []
    for c in need:
        v = used[c].to_numpy(np.float64)
        v = v[np.isfinite(v)]
        if not len(v):
            continue
        p = np.percentile(v, [0, 50, 99, 100])
        r = {"column": c, "uba_min": p[0], "uba_p50": p[1], "uba_p99": p[2], "uba_max": p[3], "uba_mean": v.mean()}
        pr = pre_dyn.get(c)
        flag = ""
        if pr:
            r.update({"pre_p1": pr["p1"], "pre_p50": pr["p50"], "pre_p99": pr["p99"], "pre_max": pr["max"], "pre_mean": pr["mean"]})
            if not (pr["p1"] <= r["uba_mean"] <= pr["p99"]):
                flag = "среднее вне p1..p99 pretraining"
            elif pr["p99"] > 0 and r["uba_p99"] > 0 and not (1 / 5 <= r["uba_p99"] / pr["p99"] <= 5):
                flag = f"p99 отличается в {r['uba_p99'] / pr['p99']:.1f} раза"
        r["flag"] = flag
        if flag:
            rep.warnings.append(f"{c}: {flag} - проверьте единицы измерения")
        rrows.append(r)
    rep.ranges = pd.DataFrame(rrows).set_index("column")

    pre_st = (pretrain_ranges or {}).get("static", {})
    srows = []
    for c in statics:
        val = float(pd.to_numeric(row[c]))
        r = {"column": c, "uba": val}
        pr = pre_st.get(c)
        flag = ""
        if pr:
            r.update({"pre_min": pr["min"], "pre_p50": pr["p50"], "pre_max": pr["max"]})
            if not (pr["min"] <= val <= pr["max"]):
                flag = "вне диапазона pretraining-бассейнов"
                rep.warnings.append(f"статик {c} = {val:.4g}: {flag} [{pr['min']:.4g}, {pr['max']:.4g}]")
        r["flag"] = flag
        srows.append(r)
    rep.statics = pd.DataFrame(srows).set_index("column")

    # ---- internal consistency of the units (target must be mm/d like Caravan)
    if "total_precipitation_sum" in used and "p_mean" in attrs.columns:
        pm_dyn = float(used["total_precipitation_sum"].mean())
        pm_attr = float(pd.to_numeric(row["p_mean"]))
        rep.info["mean_precip_dynamic"] = pm_dyn
        rep.info["p_mean_attribute"] = pm_attr
        if pm_attr > 0 and not (2 / 3 <= pm_dyn / pm_attr <= 1.5):
            rep.warnings.append(f"средние осадки в {DYNAMIC_CSV} = {pm_dyn:.2f} мм/сут, а p_mean в {ATTRIBUTES_CSV} = "
                                f"{pm_attr:.2f} мм/сут (отношение {pm_dyn / pm_attr:.2f})")
        if target in used and pm_dyn > 0:
            rr = float(used[target].mean()) / pm_dyn
            rep.info["runoff_ratio_vs_dynamic_precip"] = rr
            if rr > 1:
                rep.warnings.append(f"средний сток больше средних осадков (runoff ratio {rr:.2f}) - сток должен быть в мм/сут")
    return rep


def build_uba_frame(dyn: pd.DataFrame, attrs: pd.DataFrame, features, statics, target, basin_id,
                    exclude_years) -> pd.DataFrame:
    """Reference Cell 7: long single-basin frame with statics as columns, excluded years dropped."""
    dyn = dyn.copy()
    dyn["date"] = pd.to_datetime(dyn["date"])
    dyn = dyn.sort_values("date").reset_index(drop=True)
    row = attrs.iloc[0]
    df = dyn[["date", target] + list(features)].copy()
    df["basin_id"] = basin_id
    for c in statics:
        df[c] = float(row[c])
    if exclude_years:
        df = df[~df["date"].dt.year.isin(exclude_years)].reset_index(drop=True)
    return df


def assign_split(df, split):
    """Reference Cell 8."""
    df = df.copy(); df["split"] = None
    d = df["date"]
    df.loc[(d >= split["train"][0]) & (d <= split["train"][1]), "split"] = "train"
    df.loc[(d >= split["val"][0]) & (d <= split["val"][1]), "split"] = "val"
    df.loc[(d >= split["test"][0]) & (d <= split["test"][1]), "split"] = "test"
    return df[df["split"].notna()]
