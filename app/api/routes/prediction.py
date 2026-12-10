"""HTTP endpoints. Thin: validation in schemas, logic in the service."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.api.schemas import prediction_schema as S
from app.core.exceptions import (ArtifactError, InvalidInputError, NotFoundError, PredictionUnavailableError,
                                 SunMapError)
from app.services.prediction_service import PredictionService, get_service

router = APIRouter(prefix="/api/v1")
ERRORS = {404: {"model": S.ErrorResponse}, 422: {"model": S.ErrorResponse}, 503: {"model": S.ErrorResponse}}

#: domain exception -> HTTP status (used by the app-level exception handler)
STATUS_BY_EXCEPTION = {InvalidInputError: 422, NotFoundError: 404, PredictionUnavailableError: 503,
                       ArtifactError: 503, SunMapError: 400}


def service_dependency() -> PredictionService:
    return get_service()


@router.get("/health", response_model=S.HealthResponse, responses=ERRORS)
def health(svc: PredictionService = Depends(service_dependency)):
    return svc.health()


@router.get("/governorates", response_model=list[str], responses=ERRORS)
def governorates(svc: PredictionService = Depends(service_dependency)):
    return svc.governorates()


@router.post("/predict/potential", response_model=S.PotentialResponse, responses=ERRORS)
def potential(req: S.CoordinateRequest, svc: PredictionService = Depends(service_dependency)):
    return svc.potential(req.lat, req.lon)


@router.post("/predict/daily-range", response_model=S.DailyRangeResponse, responses=ERRORS)
def daily_range(req: S.DailyRangeRequest, svc: PredictionService = Depends(service_dependency)):
    return svc.daily_range(req.lat, req.lon, req.date)


@router.post("/predict/next-day", response_model=S.NextDayResponse, responses=ERRORS)
def next_day(req: S.NextDayRequest, svc: PredictionService = Depends(service_dependency)):
    return svc.next_day(req.governorate)


@router.post("/predict/location", response_model=S.LocationResponse, responses=ERRORS)
def location(req: S.LocationRequest, svc: PredictionService = Depends(service_dependency)):
    return svc.location(req.lat, req.lon, req.date)


@router.get("/greenhouse/climate", response_model=S.GreenhouseResponse, responses=ERRORS)
def greenhouse(governorate: str | None = Query(None), month: int | None = Query(None, ge=1, le=12),
               svc: PredictionService = Depends(service_dependency)):
    return {"rows": svc.greenhouse(governorate, month)}
