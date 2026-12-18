"""Reference constants, copied 1:1 from the Colab notebooks (notebooks/reference/).

Do NOT change these values without an explicit decision: results must stay comparable with the
Colab runs. Run-specific knobs (N, seed, smoke mode, AMP, workers) live in the config dataclasses.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

# ----------------------------------------------------------------------------- pretraining (Cell 3)
PRETRAIN_REGIONS = ["camels", "camelsgb", "camelsaus", "camelsbr", "camelscl"]
EXP_NAME, VARIANT = "camels_multiregion_streamflow_horizon7", "stl_v1"

SEQ_LEN = 30
HORIZON = 7

FEATURES = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "volumetric_soil_water_layer_1_mean",
    "snow_depth_water_equivalent_mean",
    "total_precipitation_sum",
]
TARGET = "streamflow"  # mm/d
STATIC = ["gauge_lat", "gauge_lon", "area",
          "aridity_FAO_PM", "frac_snow", "moisture_index_FAO_PM", "p_mean", "seasonality_FAO_PM"]

SNOW_THRESHOLD = None

# The coverage filter of the Colab basin list was computed with SEQ_LEN=180 (an earlier setting);
# training then used SEQ_LEN=30. With FILTER_SEQ_LEN=180 the N=300 / seed 42 sample reproduces the Colab
# log exactly (rows 2298098/219264/842103, windows 2149107/202590). Decision of 2026-12-18: keep 180.
FILTER_SEQ_LEN, FILTER_HORIZON = 180, 7

COV_TRAIN, COV_VAL, COV_TEST = 0.5, 0.5, 0.5
MIN_WIN_TRAIN, MIN_WIN_VAL, MIN_WIN_TEST = 400, 50, 150

FINETUNE_HOLDOUT_FRAC, FINETUNE_HOLDOUT_MIN, FINETUNE_HOLDOUT_MAX, HOLDOUT_SEED = 0.0, 0, 0, 42

HIDDEN, NUM_LAYERS, DROPOUT = 64, 2, 0.2
BATCH, LR, EPOCHS, PATIENCE = 512, 1e-4, 50, 15
X_SCALER, STATIC_SCALER, Y_SCALER, Y_TRANSFORM = "standard", "standard", "none", "none"
NSE_STAR_EPS = 0.1

ALL_REGIONS = PRETRAIN_REGIONS + ["ubakz"]  # kept for the saved payload; ubakz is never trained on
REGION_SPLITS = {
    "camels":    {"train": ("1980-01-01", "2003-12-31"), "val": ("2004-01-01", "2005-12-31"), "test": ("2006-01-01", "2014-12-31")},
    "camelsgb":  {"train": ("1989-01-01", "2006-12-31"), "val": ("2007-01-01", "2008-12-31"), "test": ("2009-01-01", "2015-09-30")},
    "camelsaus": {"train": ("1980-01-01", "2003-12-31"), "val": ("2004-01-01", "2005-12-31"), "test": ("2006-01-01", "2014-12-31")},
    "camelsbr":  {"train": ("1990-01-01", "2006-12-31"), "val": ("2007-01-01", "2008-12-31"), "test": ("2009-01-01", "2015-09-30")},
    "camelscl":  {"train": ("1981-01-01", "2008-12-31"), "val": ("2009-01-01", "2010-12-31"), "test": ("2011-01-01", "2018-12-31")},
    "ubakz":     {"train": ("1995-01-02", "2009-12-31"), "val": ("2010-01-01", "2011-12-31"), "test": ("2012-01-01", "2020-11-30")},
}
REGION_DISPLAY = {"camels": "CAMELS-US", "camelsgb": "CAMELS-GB", "camelsaus": "CAMELS-AUS",
                  "camelsbr": "CAMELS-BR", "camelscl": "CAMELS-CL", "ubakz": "UBA-KZ"}

SAMPLE_SEED = 42
SAMPLE_SIZES = [100, 300, 500, 1000]
SPLITS = ("train", "val", "test")

# ----------------------------------------------------------------------------- fine-tuning (Cell 3)
FT_EXP_NAME, FT_VARIANT = "uba_kz_streamflow", "ft_v1"
UBA_BASIN_ID = "ubakz_0"
UBA_SPLIT = {
    "train": ("1995-01-01", "2011-12-31"),
    "val":   ("2012-01-01", "2013-12-31"),
    "test":  ("2015-01-01", "2025-12-31"),
}
EXCLUDE_YEARS = [2014, 2022, 2023]
FT_LR, FT_BATCH, FT_EPOCHS, FT_PATIENCE = 1e-5, 128, 40, 8
FREEZE_SHARED = False


def json_splits(splits: dict) -> dict:
    """Splits as JSON stores them (tuples -> lists)."""
    return {k: {s: list(v) for s, v in d.items()} if isinstance(d, dict) else list(d)
            for k, d in splits.items()}


@dataclass
class PretrainConfig:
    n_basins: int = 300
    seed: int = 42
    sample_seed: int = SAMPLE_SEED
    exp_name: str = EXP_NAME
    variant: str = VARIANT
    regions: list = field(default_factory=lambda: list(PRETRAIN_REGIONS))
    features: list = field(default_factory=lambda: list(FEATURES))
    target: str = TARGET
    static: list = field(default_factory=lambda: list(STATIC))
    region_splits: dict = field(default_factory=lambda: {k: dict(v) for k, v in REGION_SPLITS.items()})
    seq_len: int = SEQ_LEN
    horizon: int = HORIZON
    hidden: int = HIDDEN
    num_layers: int = NUM_LAYERS
    dropout: float = DROPOUT
    batch: int = BATCH
    lr: float = LR
    epochs: int = EPOCHS
    patience: int = PATIENCE
    x_scaler: str = X_SCALER
    static_scaler: str = STATIC_SCALER
    y_scaler: str = Y_SCALER
    y_transform: str = Y_TRANSFORM
    nse_eps: float = NSE_STAR_EPS
    holdout_frac: float = FINETUNE_HOLDOUT_FRAC
    holdout_min: int = FINETUNE_HOLDOUT_MIN
    holdout_max: int = FINETUNE_HOLDOUT_MAX
    holdout_seed: int = HOLDOUT_SEED
    # run-time knobs (do not change the model or the data)
    smoke: bool = False
    max_steps_per_epoch: int | None = None
    max_val_steps: int | None = None
    amp: str | None = None                 # None -> compute.amp from settings ("none" = like Colab)
    num_workers: str | int | None = None   # None -> compute.num_workers from settings

    @classmethod
    def create(cls, smoke: bool = False, **overrides) -> "PretrainConfig":
        """Reference config; ``smoke=True`` = same code, tiny sizes (N=10, 2 epochs, 20 steps, batch 64)."""
        base = dict(smoke=True, n_basins=10, epochs=2, max_steps_per_epoch=20, batch=64) if smoke else {}
        base.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**base)

    def reference_cfg(self) -> dict:
        """The ``cfg`` dict of the Colab notebook (saved as config.json)."""
        return dict(seq_len=self.seq_len, horizon=self.horizon, hidden=self.hidden,
                    num_layers=self.num_layers, dropout=self.dropout, batch=self.batch, lr=self.lr,
                    epochs=self.epochs, patience=self.patience, nse_eps=self.nse_eps,
                    y_transform=self.y_transform)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["region_splits"] = json_splits(self.region_splits)
        return d


@dataclass
class FinetuneConfig:
    seed: int = 42
    ft_exp_name: str = FT_EXP_NAME
    ft_variant: str = FT_VARIANT
    basin_id: str = UBA_BASIN_ID
    split: dict = field(default_factory=lambda: dict(UBA_SPLIT))
    exclude_years: list = field(default_factory=lambda: list(EXCLUDE_YEARS))
    lr: float = FT_LR
    batch: int = FT_BATCH
    epochs: int = FT_EPOCHS
    patience: int = FT_PATIENCE
    freeze_shared: bool = FREEZE_SHARED
    nse_eps: float = NSE_STAR_EPS
    smoke: bool = False
    max_steps_per_epoch: int | None = None
    max_val_steps: int | None = None
    amp: str | None = None                 # None -> compute.amp from settings
    num_workers: str | int = 0             # single basin: worker processes cost more than they save

    @classmethod
    def create(cls, smoke: bool = False, **overrides) -> "FinetuneConfig":
        """Reference FT config; ``smoke=True`` = 2 epochs on the real UBA data."""
        base = dict(smoke=True, epochs=2) if smoke else {}
        base.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**base)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["split"] = {k: list(v) for k, v in self.split.items()}
        return d
