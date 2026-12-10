"""Coordinates API inputs, validation and inference; returns plain dicts."""
from __future__ import annotations

from datetime import date as date_type

from app.core.exceptions import InvalidInputError, NotFoundError
from app.core.logging import get_logger
from app.ml.inference import predictor as P
from app.models.model_loader import ModelBundle, get_bundle
from app.utils.helpers import validate_coordinates

log = get_logger(__name__)


class PredictionService:
    def __init__(self, bundle: ModelBundle):
        self.bundle = bundle

    def resolve_governorate(self, name: str) -> str:
        """Case-insensitive match against known governorates."""
        if not isinstance(name, str) or not name.strip():
            raise InvalidInputError("governorate must be a non-empty string.")
        by_lower = {g.lower(): g for g in self.bundle.governorates}
        try:
            return by_lower[name.strip().lower()]
        except KeyError:
            raise NotFoundError(f"Unknown governorate '{name}'. Available: {self.bundle.governorates}") from None

    @staticmethod
    def _check_date(d: date_type | None) -> date_type | None:
        if d is not None and not isinstance(d, date_type):
            raise InvalidInputError("date must be a valid calendar date (YYYY-MM-DD).")
        return d

    def governorates(self) -> list[str]:
        return self.bundle.governorates

    def potential(self, lat: float, lon: float) -> dict:
        lat, lon = validate_coordinates(lat, lon)
        return P.potential_at(self.bundle, lat, lon)

    def daily_range(self, lat: float, lon: float, date: date_type) -> dict:
        lat, lon = validate_coordinates(lat, lon)
        return P.daily_range_at(self.bundle, lat, lon, self._check_date(date))

    def next_day(self, governorate: str) -> dict:
        return P.forecast_next_day(self.bundle, self.resolve_governorate(governorate))

    def location(self, lat: float, lon: float, date: date_type | None = None) -> dict:
        lat, lon = validate_coordinates(lat, lon)
        return P.app_response(self.bundle, lat, lon, self._check_date(date))

    def greenhouse(self, governorate: str | None = None, month: int | None = None) -> list[dict]:
        gov = self.resolve_governorate(governorate) if governorate else None
        return P.greenhouse_climate(self.bundle, gov, month)

    def health(self) -> dict:
        md = self.bundle.metadata
        return {"status": "ok", "artifact_version": md.get("artifact_version"), "created_utc": md.get("created_utc"),
                "governorates": len(self.bundle.governorates)}


def get_service() -> PredictionService:
    """Service bound to the cached model bundle (loaded once)."""
    return PredictionService(get_bundle())
