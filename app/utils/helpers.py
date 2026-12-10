"""Shared mathematical / validation helpers (used by training, evaluation and inference)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.core.config import SPATIAL_IDW_POWER, TARGET_COL
from app.core.exceptions import InvalidInputError

EARTH_RADIUS_KM = 6371.0
DAYS_PER_MONTH = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km (scalars or numpy arrays)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def idw_monthly(train: pd.DataFrame, qlat: float, qlon: float, p: float = SPATIAL_IDW_POWER,
                value_col: str = TARGET_COL) -> dict[int, float]:
    """Inverse-distance-weighted monthly value at (qlat, qlon) from rows with columns month, lat, lon, value_col."""
    out: dict[int, float] = {}
    for m in range(1, 13):
        t = train[train.month == m]
        d = np.maximum(haversine_km(qlat, qlon, t.lat.to_numpy(), t.lon.to_numpy()), 1e-6)
        w = 1 / d ** p
        out[m] = float((w * t[value_col].to_numpy()).sum() / w.sum())
    return out


def monthly_cyclic_frame(lat: float, lon: float, months=range(1, 13)) -> pd.DataFrame:
    """Rows (lat, lon, msin, mcos) for the monthly spatial model."""
    m = np.asarray(list(months), dtype=float)
    return pd.DataFrame({"lat": lat, "lon": lon, "msin": np.sin(2 * np.pi * m / 12), "mcos": np.cos(2 * np.pi * m / 12)})


def daily_cyclic_frame(lat, lon, doy) -> pd.DataFrame:
    """Rows (lat, lon, dsin, dcos) for the daily P10/P50/P90 model; accepts scalars or arrays."""
    doy = np.atleast_1d(np.asarray(doy, dtype=float))
    return pd.DataFrame({"lat": np.broadcast_to(lat, doy.shape), "lon": np.broadcast_to(lon, doy.shape),
                         "dsin": np.sin(2 * np.pi * doy / 365.25), "dcos": np.cos(2 * np.pi * doy / 365.25)})


def validate_coordinates(lat: float, lon: float) -> tuple[float, float]:
    """Raise InvalidInputError unless lat/lon are finite and within geographic bounds."""
    try:
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError) as exc:
        raise InvalidInputError("Latitude and longitude must be numbers.") from exc
    if not (np.isfinite(lat) and np.isfinite(lon)):
        raise InvalidInputError("Latitude and longitude must be finite numbers.")
    if not -90 <= lat <= 90:
        raise InvalidInputError(f"Latitude {lat} is outside [-90, 90].")
    if not -180 <= lon <= 180:
        raise InvalidInputError(f"Longitude {lon} is outside [-180, 180].")
    return lat, lon
