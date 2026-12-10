"""Dataset loading, integrity checks, date handling and next-day target construction."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from app.core.config import REQUIRED_COLUMNS, TARGET_COL
from app.core.exceptions import DataValidationError
from app.core.logging import get_logger

log = get_logger(__name__)


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Read the merged dataset, build `date`, sort by (governorate, date).

    Missing values are NOT filled here: `elevation_m` is NaN for Rif Dimashq (never invented);
    HistGB uses NaN natively, Ridge/RF use a train-median imputer inside their pipelines.
    """
    path = Path(path)
    if not path.exists():
        raise DataValidationError(f"Dataset not found: {path}")
    raw = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise DataValidationError(f"Dataset is missing required columns: {missing}")
    df = raw.drop(columns=[c for c in raw.columns if c.startswith("Unnamed")])   # leftover export index
    try:
        df["date"] = pd.to_datetime(df[["year", "month", "day"]])
    except Exception as exc:
        raise DataValidationError(f"Invalid year/month/day values: {exc}") from exc
    df = df.sort_values(["governorate", "date"]).reset_index(drop=True)
    log.info("Loaded %s rows, %s -> %s", df.shape, df.date.min().date(), df.date.max().date())
    return df


def validate_integrity(df: pd.DataFrame) -> None:
    """No duplicates, no date gaps (lags/target depend on it), file's pv_lag1 equals yesterday's PV."""
    if df.duplicated(["governorate", "date"]).any():
        raise DataValidationError("duplicate (governorate, date)")
    gaps = df.groupby("governorate")["date"].diff().dt.days.dropna()
    if not (gaps == 1).all():
        raise DataValidationError("missing days: lags/target would be wrong")
    shifted = df.groupby("governorate")[TARGET_COL].shift(1)
    ok = shifted.notna()
    if not np.allclose(df.loc[ok, "pv_lag1"], shifted[ok]):
        raise DataValidationError("pv_lag1 in the file is not yesterday's PV")
    log.info("Integrity checks passed (no duplicates, no date gaps, lags consistent)")


def find_identical_series(df: pd.DataFrame) -> tuple[pd.Series, list[list[str]]]:
    """Governorates whose PV series are identical (same source grid cell).

    Returns (signature per governorate, list of twin groups). Damascus / Rif Dimashq are collapsed
    later into one spatial group so leave-one-out spatial validation does not leak the twin.
    """
    sig = df.groupby("governorate")[TARGET_COL].apply(lambda s: hash(tuple(np.round(s.values, 6))))
    grouped = sig.groupby(sig).apply(lambda s: list(s.index))
    twins = [t for t in grouped if len(t) > 1]
    log.info("Governorates with IDENTICAL PV series: %s", twins)
    return sig, twins


def build_next_day_target(df: pd.DataFrame) -> pd.DataFrame:
    """Add `target_next_day_pv` and `target_date` to `df` (in place) and return rows with a valid target.

    Target = PV of day t+1 within the same governorate, only if the next row is exactly one calendar day later.
    """
    g = df.groupby("governorate")
    df["target_next_day_pv"] = g[TARGET_COL].shift(-1)
    step = (g["date"].shift(-1) - df["date"]).dt.days
    df.loc[step != 1, "target_next_day_pv"] = np.nan
    df["target_date"] = df["date"] + pd.Timedelta(days=1)
    data = df.dropna(subset=["target_next_day_pv"]).copy()
    log.info("Rows with a valid next-day target: %d / %d", len(data), len(df))
    return data
