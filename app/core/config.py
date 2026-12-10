"""Central configuration: paths, seeds, model hyper-parameters, split and spatial settings.

Every assumption from the original notebook lives here. Paths can be overridden with
environment variables (SUNMAP_DATA_PATH, SUNMAP_ARTIFACT_DIR, SUNMAP_LOG_LEVEL).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# ------------------------------------------------------------------ paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = Path(os.environ.get("SUNMAP_DATA_PATH", PROJECT_ROOT / "datasets" / "processed" / "final_data.csv"))
ARTIFACT_DIR = Path(os.environ.get("SUNMAP_ARTIFACT_DIR", PROJECT_ROOT / "app" / "models" / "trained"))
ARTIFACT_PATH = ARTIFACT_DIR / "sunmap_models.joblib"
REPORTS_DIR = ARTIFACT_DIR / "reports"
LOG_LEVEL = os.environ.get("SUNMAP_LOG_LEVEL", "INFO")

# Artifact schema (bump when the saved dictionary changes incompatibly)
ARTIFACT_VERSION = 1
ARTIFACT_REQUIRED_KEYS = (
    "forecaster", "climatology", "range_models", "spatial_gb", "mclim", "centres_gov",
    "feats", "best_params", "use_anomaly", "use_ensemble", "extrapolation_km",
)
ARTIFACT_OPTIONAL_KEYS = ("recent_history", "greenhouse_climate", "metadata")

# ------------------------------------------------------------------ core constants (from notebook)
SEED = 42
TARGET_COL = "photovoltaic_energy_kwh_per_kwp"   # daily PV yield, kWh per kWp
QUANTILES = (0.1, 0.5, 0.9)
# ASSUMPTION (notebook, not from the files): warn if a point is farther than this from every sample centre
EXTRAPOLATION_KM = 75
SPATIAL_IDW_POWER = 2
SPATIAL_FEATS = ["lat", "lon", "msin", "mcos"]       # monthly spatial model
DAILY_RANGE_FEATS = ["lat", "lon", "dsin", "dcos"]   # daily P10/P50/P90 model
INFERENCE_HISTORY_ROWS = 3                           # rows needed to rebuild rolling features (kt_roll3)


@dataclass(frozen=True)
class TrainingConfig:
    """Chronological split (by TARGET-day year) and tuning settings."""
    train_end: int = 2020
    val_year: int = 2021
    test_start: int = 2022
    cv_val_years: tuple[int, ...] = (2019, 2020, 2021)   # expanding-window, year-blocked folds
    clim_half_window: int = 7                             # +-7 day circular smoothing
    n_tune_iter: int = 8
    importance_threshold: float = 1e-4   # ASSUMPTION (notebook): drop features with permutation importance <= this
    permutation_sample: int = 15000
    permutation_repeats: int = 5


DEFAULT_TRAINING = TrainingConfig()

# ------------------------------------------------------------------ features
FEATS_A = [
    "global_horizontal_irradiance_kwh_m2", "clear_sky_irradiance_kwh_m2", "air_temperature_celsius",
    "relative_humidity_percent", "wind_speed_meters_per_second", "precipitation_millimeters", "has_precipitation",
    "atmospheric_clearness_index", TARGET_COL, "pv_lag1", "pv_lag2", "pv_lag3", "pv_lag7",
    "ghi_roll7", "temp_roll7", "doy_sin", "doy_cos", "lat", "lon", "elevation_m",
]  # columns exactly as delivered in the file
ENGINEERED_FEATS = ["tgt_doy_sin", "tgt_doy_cos", "clim_next", "clim_t", "anom_t", "anom_mean3",
                    "pv_mean3", "pv_trend", "kt_roll3", "rain_log1p"]
FEATS_B = [f for f in FEATS_A if f not in ("doy_sin", "doy_cos")] + ENGINEERED_FEATS
# NOT used: year, month/day/DOY/season, target_date.
REQUIRED_COLUMNS = sorted(set(FEATS_A) | {"year", "month", "day", "governorate", "DOY"})

# ------------------------------------------------------------------ model hyper-parameters
HGB_DEFAULT_PARAMS = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0)
RF_PARAMS = dict(n_estimators=100, max_depth=14, min_samples_leaf=30, max_samples=0.4, n_jobs=-1)
RIDGE_ALPHA = 1.0
NEXT_DAY_QUANTILE_PARAMS = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=50)
SPATIAL_GB_PARAMS = dict(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8)
RANGE_QUANTILE_PARAMS = dict(learning_rate=0.1, max_iter=80, max_leaf_nodes=15, min_samples_leaf=100)
TUNING_SPACE = {
    "learning_rate": [0.03, 0.05, 0.1], "max_iter": [150, 300, 500], "max_leaf_nodes": [15, 31, 63],
    "min_samples_leaf": [20, 50, 100, 200], "l2_regularization": [0.0, 1.0, 10.0], "max_depth": [None, 6, 10],
}
INT_PARAMS = ("max_iter", "max_leaf_nodes", "min_samples_leaf", "max_depth")
