"""Inference functions (stateless; take a ModelBundle). Never train or touch the dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.core.config import QUANTILES
from app.core.exceptions import InvalidInputError, NotFoundError, PredictionUnavailableError
from app.ml.preprocessing.feature_engineering import prepare_inference_features
from app.models.model_loader import ModelBundle
from app.utils.helpers import (DAYS_PER_MONTH, daily_cyclic_frame, haversine_km, idw_monthly, monthly_cyclic_frame,
                               validate_coordinates)

PV_NOTE = "Simulated technical potential from the project's PV dataset; not an engineering design."
FORECAST_NOTE = "Uses the last observed day of the nearest governorate in the dataset (not live data)."


def nearest_centre(bundle: ModelBundle, lat: float, lon: float) -> tuple[str, float]:
    c = bundle.centres_gov
    d = haversine_km(lat, lon, c.lat.to_numpy(), c.lon.to_numpy())
    i = int(np.argmin(d))
    return str(c.governorate.iloc[i]), float(d[i])


def potential_at(bundle: ModelBundle, lat: float, lon: float) -> dict:
    """Monthly + annual PV potential (IDW p=2 averaged 50/50 with spatial gradient boosting)."""
    lat, lon = validate_coordinates(lat, lon)
    idw = idw_monthly(bundle.mclim, lat, lon)
    gbm = bundle.spatial_gb.predict(monthly_cyclic_frame(lat, lon))
    monthly = {m: 0.5 * idw[m] + 0.5 * float(gbm[m - 1]) for m in range(1, 13)}
    gov, dist = nearest_centre(bundle, lat, lon)
    return {"lat": lat, "lon": lon,
            "annual_kwh_per_kwp": float(round(sum(monthly[m] * DAYS_PER_MONTH[m - 1] for m in monthly), 0)),
            "monthly_mean_daily_kwh_per_kwp": {m: round(v, 3) for m, v in monthly.items()},
            "nearest_governorate": gov, "distance_to_nearest_centre_km": round(dist, 1),
            "extrapolation_warning": bool(dist > bundle.extrapolation_km), "note": PV_NOTE}


def daily_range_at(bundle: ModelBundle, lat: float, lon: float, date) -> dict:
    """Climatological P10/P50/P90 for the day-of-year of `date` at (lat, lon)."""
    lat, lon = validate_coordinates(lat, lon)
    try:
        ts = pd.Timestamp(date)
    except (ValueError, TypeError) as exc:
        raise InvalidInputError(f"Invalid date: {date!r}") from exc
    if pd.isna(ts):
        raise InvalidInputError(f"Invalid date: {date!r}")
    X = daily_cyclic_frame(lat, lon, ts.dayofyear)
    p10, p50, p90 = (float(bundle.range_models[q].predict(X)[0]) for q in QUANTILES)
    return {"date": str(ts.date()), "P10": round(min(p10, p50), 3), "P50": round(p50, 3), "P90": round(max(p90, p50), 3)}


def forecast_next_day(bundle: ModelBundle, governorate: str, history: pd.DataFrame | None = None) -> dict:
    """Next-day PV + P10/P50/P90 from the latest observed day(s) of `governorate`.

    `history` defaults to the recent rows stored in the artifact; pass a frame with the dataset's columns
    to forecast from newer observations.
    """
    if governorate not in bundle.governorates:
        raise NotFoundError(f"Unknown governorate '{governorate}'.")
    hist = bundle.recent_history if history is None else history
    if hist is None:
        raise PredictionUnavailableError("Artifact has no recent observations; retrain to enable next-day forecasts.")
    X = prepare_inference_features(hist, governorate, bundle.climatology, bundle.feats)
    lo, md, hi = bundle.forecaster.predict_range(X)
    return {"governorate": governorate, "forecast_for": str(X["target_date"].iloc[0].date()),
            "pv_kwh_per_kwp": round(float(bundle.forecaster.predict(X)[0]), 3),
            "P10": round(float(lo[0]), 3), "P50": round(float(md[0]), 3), "P90": round(float(hi[0]), 3)}


def app_response(bundle: ModelBundle, lat: float, lon: float, date=None) -> dict:
    """Combined response: potential, optional daily range, next-day forecast of the nearest governorate."""
    lat, lon = validate_coordinates(lat, lon)
    gov, dist = nearest_centre(bundle, lat, lon)
    out = {"potential": potential_at(bundle, lat, lon), "daily_range": None, "next_day_forecast": None}
    if date is not None:
        out["daily_range"] = daily_range_at(bundle, lat, lon, date)
    try:
        out["next_day_forecast"] = {**forecast_next_day(bundle, gov), "based_on_governorate": gov,
                                    "distance_km": round(dist, 1), "warning": FORECAST_NOTE}
    except PredictionUnavailableError:
        out["next_day_forecast"] = None
    return out


def greenhouse_climate(bundle: ModelBundle, governorate: str | None = None, month: int | None = None) -> list[dict]:
    """Descriptive monthly climate per governorate (no suitability score)."""
    g = bundle.greenhouse_climate
    if g is None:
        raise PredictionUnavailableError("Artifact has no greenhouse climate table; retrain to enable it.")
    if governorate is not None:
        if governorate not in bundle.governorates:
            raise NotFoundError(f"Unknown governorate '{governorate}'.")
        g = g[g.governorate == governorate]
    if month is not None:
        if not 1 <= month <= 12:
            raise InvalidInputError("month must be between 1 and 12.")
        g = g[g.month == month]
    return g.to_dict(orient="records")
