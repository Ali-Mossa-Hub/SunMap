"""Climatology, calendar/lag features, chronological split, spatial tables.

Used identically by training and inference. A forecast issued at the end of day t only uses
information of day t and earlier plus the calendar of t+1 (no future weather).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.core.config import (DEFAULT_TRAINING, INFERENCE_HISTORY_ROWS, TARGET_COL, TrainingConfig)
from app.core.exceptions import PredictionUnavailableError
from app.utils.helpers import daily_cyclic_frame


# ------------------------------------------------------------------ climatology & features
def fit_climatology(hist: pd.DataFrame, half: int = DEFAULT_TRAINING.clim_half_window) -> pd.DataFrame:
    """Mean PV per (governorate, day-of-year), circularly smoothed. Fit ONLY on historical/training rows."""
    t = hist.groupby(["governorate", "DOY"])[TARGET_COL].mean().unstack("DOY").reindex(columns=range(1, 367))
    t = t.T.interpolate(limit_direction="both").T
    ext = pd.concat([t.iloc[:, -half:], t, t.iloc[:, :half]], axis=1)
    sm = ext.T.rolling(2 * half + 1, center=True).mean().T.iloc[:, half:-half]
    sm.columns = range(1, 367)
    return sm


def build_features(d: pd.DataFrame, clim: pd.DataFrame) -> pd.DataFrame:
    """Engineered features for rows `d` (needs DOY, target_date, pv lags, clearness index, precipitation)."""
    d = d.copy()
    arr = clim.to_numpy()
    gi = d["governorate"].map({g: i for i, g in enumerate(clim.index)}).to_numpy()
    if np.isnan(gi.astype(float)).any():
        raise PredictionUnavailableError("Governorate not present in the fitted climatology.")
    gi = gi.astype(int)
    doy_t = d["DOY"].to_numpy()
    doy_n = d["target_date"].dt.dayofyear.to_numpy()

    def cl(doy, k=0):
        return arr[gi, (doy - 1 - k) % 366]

    d["tgt_doy_sin"] = np.sin(2 * np.pi * doy_n / 365.25)
    d["tgt_doy_cos"] = np.cos(2 * np.pi * doy_n / 365.25)
    d["clim_next"] = cl(doy_n)
    d["clim_t"] = cl(doy_t)
    d["pv_mean3"] = d[[TARGET_COL, "pv_lag1", "pv_lag2"]].mean(axis=1)
    d["pv_trend"] = d[TARGET_COL] - d["pv_lag1"]
    d["anom_t"] = d[TARGET_COL] - d["clim_t"]
    d["anom_mean3"] = d["pv_mean3"] - (cl(doy_t) + cl(doy_t, 1) + cl(doy_t, 2)) / 3
    d["kt_roll3"] = d.groupby("governorate")["atmospheric_clearness_index"].transform(
        lambda s: s.rolling(3, min_periods=1).mean())
    d["rain_log1p"] = np.log1p(d["precipitation_millimeters"])
    return d


def build_feature_frame(data: pd.DataFrame, full_history: pd.DataFrame, hist_end: pd.Timestamp,
                        half: int = DEFAULT_TRAINING.clim_half_window) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit climatology on `full_history` rows with date <= hist_end (no leakage), then build features for `data`."""
    clim = fit_climatology(full_history[full_history["date"] <= hist_end], half)
    return build_features(data, clim), clim


def add_target_year(data: pd.DataFrame) -> pd.DataFrame:
    data["tgt_year"] = data["target_date"].dt.year
    return data


def chronological_masks(d: pd.DataFrame, cfg: TrainingConfig = DEFAULT_TRAINING):
    """(train, validation, test) boolean masks by the year of the TARGET day. Nothing is shuffled."""
    return (d.tgt_year <= cfg.train_end), (d.tgt_year == cfg.val_year), (d.tgt_year >= cfg.test_start)


# ------------------------------------------------------------------ inference preparation
def prepare_inference_features(history: pd.DataFrame, governorate: str, clim: pd.DataFrame,
                               feats: list[str]) -> pd.DataFrame:
    """One feature row for the day after the latest observation of `governorate`.

    Uses the last `INFERENCE_HISTORY_ROWS` rows so the 3-day rolling feature (kt_roll3) matches training.
    Raises PredictionUnavailableError if required inputs/features are missing.
    """
    h = history[history.governorate == governorate].sort_values("date").tail(INFERENCE_HISTORY_ROWS).copy()
    if h.empty:
        raise PredictionUnavailableError(f"No recent observations available for '{governorate}'.")
    h["target_date"] = h["date"] + pd.Timedelta(days=1)
    X = build_features(h, clim).tail(1)
    missing = [f for f in feats if f not in X.columns]
    if missing:
        raise PredictionUnavailableError(f"Required features unavailable: {missing}")
    return X


# ------------------------------------------------------------------ spatial tables
def build_spatial_tables(df: pd.DataFrame, sig: pd.Series):
    """Spatial groups (identical series merged), centres, one-row-per-(group, day) frame, monthly climatology.

    Adds `sgroup` to `df` (in place). Returns (centres, dd, mclim, centres_gov).
    """
    members: dict = {}
    for gname, s in sig.items():
        members.setdefault(s, []).append(gname)
    gid = {gname: " + ".join(sorted(m)) for m in members.values() for gname in m}
    df["sgroup"] = df["governorate"].map(gid)
    centres = df.groupby("sgroup").agg(lat=("lat", "mean"), lon=("lon", "mean"),
                                       elevation_m=("elevation_m", "mean")).reset_index()
    dd = df.drop_duplicates(["sgroup", "date"]).copy()     # identical twins collapsed
    mclim = dd.groupby(["sgroup", "month"])[TARGET_COL].mean().reset_index()   # long-term monthly mean daily PV
    mclim = mclim.merge(centres[["sgroup", "lat", "lon"]], on="sgroup")
    mclim["msin"] = np.sin(2 * np.pi * mclim.month / 12)
    mclim["mcos"] = np.cos(2 * np.pi * mclim.month / 12)
    centres_gov = df.groupby("governorate").agg(lat=("lat", "first"), lon=("lon", "first")).reset_index()
    return centres, dd, mclim, centres_gov


def daily_range_frame(d: pd.DataFrame) -> pd.DataFrame:
    """(lat, lon, dsin, dcos) for rows of d (uses DOY) — features of the daily P10/P50/P90 models."""
    return daily_cyclic_frame(d.lat.to_numpy(), d.lon.to_numpy(), d.DOY.to_numpy())


def build_greenhouse_climate(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive monthly climate per governorate. No suitability score (no label exists in the data)."""
    return (df.groupby(["governorate", "month"]).agg(
        temp_mean=("air_temperature_celsius", "mean"), temp_min_daily=("air_temperature_celsius", "min"),
        rh_mean=("relative_humidity_percent", "mean"), wind_mean=("wind_speed_meters_per_second", "mean"),
        rain_mm_per_day=("precipitation_millimeters", "mean"), pv_mean=(TARGET_COL, "mean")).round(3).reset_index())
