"""Request/response schemas with field and coordinate validation."""
from __future__ import annotations

from datetime import date as date_type

from pydantic import BaseModel, Field


class CoordinateRequest(BaseModel):
    lat: float = Field(..., ge=-90, le=90, allow_inf_nan=False, description="Latitude (degrees)")
    lon: float = Field(..., ge=-180, le=180, allow_inf_nan=False, description="Longitude (degrees)")


class DailyRangeRequest(CoordinateRequest):
    date: date_type = Field(..., description="Calendar date (YYYY-MM-DD); only its day-of-year is used")


class LocationRequest(CoordinateRequest):
    date: date_type | None = Field(None, description="Optional date for the daily P10/P50/P90 range")


class NextDayRequest(BaseModel):
    governorate: str = Field(..., min_length=1, max_length=64)


class PotentialResponse(BaseModel):
    lat: float
    lon: float
    annual_kwh_per_kwp: float
    monthly_mean_daily_kwh_per_kwp: dict[int, float]
    nearest_governorate: str
    distance_to_nearest_centre_km: float
    extrapolation_warning: bool
    note: str


class DailyRangeResponse(BaseModel):
    date: str
    P10: float
    P50: float
    P90: float


class NextDayResponse(BaseModel):
    governorate: str
    forecast_for: str
    pv_kwh_per_kwp: float
    P10: float
    P50: float
    P90: float


class NextDayLocationResponse(NextDayResponse):
    based_on_governorate: str
    distance_km: float
    warning: str


class LocationResponse(BaseModel):
    potential: PotentialResponse
    daily_range: DailyRangeResponse | None = None
    next_day_forecast: NextDayLocationResponse | None = None


class GreenhouseClimateRow(BaseModel):
    governorate: str
    month: int
    temp_mean: float
    temp_min_daily: float
    rh_mean: float
    wind_mean: float
    rain_mm_per_day: float
    pv_mean: float


class GreenhouseResponse(BaseModel):
    note: str = "Descriptive climate only; no greenhouse suitability score is computed."
    rows: list[GreenhouseClimateRow]


class HealthResponse(BaseModel):
    status: str
    artifact_version: int | None = None
    created_utc: str | None = None
    governorates: int


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail
